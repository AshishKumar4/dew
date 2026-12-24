"""Recurrence (GDN / KDA / SSD) and causal depthwise Conv1D `rime.*` composites."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax import lax

from .common import AttrInput, CompositeOut, _emit, _take_optional


def _step_update_f32(h: jax.Array, q: jax.Array, k: jax.Array, v: jax.Array,
                     g: jax.Array | None, beta: jax.Array | None, skip: jax.Array | None,
                     *, decay: str, delta_rule: bool) -> tuple[jax.Array, jax.Array]:
    # h: [..., Dk, Dv], q/k: [..., Dk], v: [..., Dv]; g is base-2 log decay (`ex2` in PTX).
    if decay == "per_head" and g is not None:
        h = h * jnp.exp2(g[..., None, None])
    elif decay == "per_key_dim" and g is not None:
        h = h * jnp.exp2(g[..., :, None])
    if delta_rule and beta is not None:
        pred = jnp.einsum("...k,...kv->...v", k, h)
        upd = (v - pred) * beta[..., None]
        h = h + jnp.einsum("...k,...v->...kv", k, upd)
    else:
        h = h + jnp.einsum("...k,...v->...kv", k, v)
    y = jnp.einsum("...k,...kv->...v", q, h)
    if skip is not None:
        y = y + skip[..., None] * v
    return y, h


def _recurrence_step_decomp(*operands: jax.Array, decay: str, delta_rule: bool, has_skip: bool,
                            has_state_in: bool, has_state_out: bool, has_active: bool = False,
                            accurate: bool = False, uses_pdl: bool = False) -> CompositeOut:
    del accurate, uses_pdl
    q, k, v = operands[:3]
    bsz, heads, dk = q.shape
    dv = v.shape[2]
    (h_opt, g_opt, b_opt, s_opt, act_opt), _ = _take_optional(
        operands, 3, has_state_in, decay != "none", delta_rule, has_skip, has_active)
    h_in = h_opt.astype(jnp.float32) if h_opt is not None else jnp.zeros((bsz, heads, dk, dv), jnp.float32)
    g = g_opt.astype(jnp.float32) if g_opt is not None else None
    beta = b_opt.astype(jnp.float32) if b_opt is not None else None
    skip = s_opt.astype(jnp.float32)[None, :] if s_opt is not None else None
    y, h_out = _step_update_f32(h_in, q.astype(jnp.float32), k.astype(jnp.float32),
                                v.astype(jnp.float32), g, beta, skip,
                                decay=decay, delta_rule=delta_rule)
    y_io = y.astype(q.dtype)
    if act_opt is not None:
        active = act_opt.astype(jnp.bool_)
        y_io = jnp.where(active[:, None, None], y_io, jnp.zeros((), y_io.dtype))
        h_out = jnp.where(active[:, None, None, None], h_out, h_in)
    return (y_io, h_out) if has_state_out else y_io


def recurrence_step(q: jax.Array, k: jax.Array, v: jax.Array, *extra: jax.Array,
                    decay: str = "per_head", delta_rule: bool = True, has_skip: bool = False,
                    has_state_in: bool = True, has_state_out: bool = True,
                    has_active: bool = False, accurate: bool = False,
                    uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.recurrence_step` single-step decode update."""
    attrs: dict[str, bool | str] = {
        "decay": decay,
        "delta_rule": delta_rule,
        "has_skip": has_skip,
        "has_state_in": has_state_in,
        "has_state_out": has_state_out,
        "accurate": accurate,
        "uses_pdl": uses_pdl,
    }
    if has_active:
        attrs["has_active"] = True
    return _emit("rime.recurrence_step", _recurrence_step_decomp, q, k, v, *extra, **attrs)


def recurrence_step_staged(*operands: jax.Array, meaning: Callable[..., tuple[jax.Array, ...]],
                           **attrs: AttrInput) -> tuple[jax.Array, ...]:
    """Emit `rime.recurrence_step_staged`, a call's `S` decode tokens stepped in one launch, the state and a
    conv's history held on chip across them: its operands in Rime's order (a conv's token `[B, S, C]`,
    history `[B, K - 1, C]`, taps `[C, K]` and bias, or the queries and keys `[B, S, Hk, Dk]` and values;
    the state `[B, Hv, Dk, Dv]`, the base-2 log decay, the write gate, the skip's `D`, the tokens' activity
    `[B, S]` int32, the gated norm's gate `[B, S, Hv, Dv]` and weight `[Dv]`, each where `attrs` state
    one), its results the output `[B, S, Hv, Dv]`, each token's state `[S, B, Hv, Dk, Dv]` and, with a
    conv, history `[S, B, K - 1, C]`. Its decomposition is its caller's `meaning`, the decode step's own
    arithmetic (`dew.nn.kernels.recurrence.steps`)."""
    return _emit("rime.recurrence_step_staged", meaning, *operands, **attrs)


def _recurrence_step_pool_decomp(*operands: jax.Array, decay: str, delta_rule: bool,
                                 has_skip: bool, accurate: bool,
                                 uses_pdl: bool) -> tuple[jax.Array, jax.Array]:
    del accurate, uses_pdl
    q, k, v, pool, src_slots, dst_slots = operands[:6]
    (g_opt, b_opt, s_opt), _ = _take_optional(operands, 6, decay != "none", delta_rule, has_skip)
    g = g_opt.astype(jnp.float32) if g_opt is not None else None
    beta = b_opt.astype(jnp.float32) if b_opt is not None else None
    skip = s_opt.astype(jnp.float32)[None, :] if s_opt is not None else None
    h_in = pool[src_slots].astype(jnp.float32)
    y, h_out = _step_update_f32(h_in, q.astype(jnp.float32), k.astype(jnp.float32),
                                v.astype(jnp.float32), g, beta, skip,
                                decay=decay, delta_rule=delta_rule)
    return y.astype(q.dtype), pool.at[dst_slots].set(h_out)


def recurrence_step_pool(q: jax.Array, k: jax.Array, v: jax.Array, pool: jax.Array,
                         src_slots: jax.Array, dst_slots: jax.Array, *extra: jax.Array,
                         decay: str = "per_head", delta_rule: bool = True, has_skip: bool = False,
                         accurate: bool = False, uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.recurrence_step_pool` slot-indexed state-pool decode."""
    return _emit(
        "rime.recurrence_step_pool", _recurrence_step_pool_decomp,
        q, k, v, pool, src_slots, dst_slots, *extra,
        decay=decay, delta_rule=delta_rule, has_skip=has_skip, accurate=accurate, uses_pdl=uses_pdl)


def _recurrent_seq_f32(q: jax.Array, k: jax.Array, v: jax.Array, g: jax.Array | None,
                       beta: jax.Array | None, skip: jax.Array | None, h0: jax.Array,
                       *, decay: str, delta_rule: bool) -> tuple[jax.Array, jax.Array]:
    # q, k: [BH, T, Dk], v: [BH, T, Dv], h0: [BH, Dk, Dv]
    def scan_body(h: jax.Array, xs: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        qt, kt, vt, gt, bt = xs
        y, h_next = _step_update_f32(h, qt, kt, vt, gt if decay != "none" else None,
                                     bt if delta_rule else None, skip,
                                     decay=decay, delta_rule=delta_rule)
        return h_next, y

    seq = q.shape[1]
    dummy = jnp.zeros((seq,), dtype=jnp.float32)
    g_seq = g.swapaxes(0, 1) if g is not None else dummy
    b_seq = beta.swapaxes(0, 1) if beta is not None else dummy
    h_final, ys = lax.scan(
        scan_body,
        h0,
        (q.swapaxes(0, 1), k.swapaxes(0, 1), v.swapaxes(0, 1), g_seq, b_seq),
    )
    return ys.swapaxes(0, 1), h_final


def _chunks(x: jax.Array, nchunks: int, work) -> jax.Array:
    """`x` `[BH, T, ...]` in `work`, its tokens cut into `nchunks` chunks, `[BH, NC, C, ...]`."""
    return x.astype(work).reshape(x.shape[0], nchunks, x.shape[1] // nchunks, *x.shape[2:])


def _chunk_decays(g: jax.Array | None, decay: str, nchunks: int, work, leading: tuple[int, ...]) -> jax.Array:
    """Each chunk's cumulative base-2 log decays `[BH, NC, C, 1]` a head's or `[BH, NC, C, Dk]` a key
    dimension's (`g` `[BH, T]` or `[BH, T, Dk]`), zeros without a decay, `leading` `[BH, NC, C]`."""
    if g is None or decay == "none":
        return jnp.zeros((*leading, 1), work)
    chunked = _chunks(g, nchunks, work)
    return chunked[..., None] if decay == "per_head" else chunked


def _causal_decays(gc: jax.Array, *, strict: bool = False) -> jax.Array:
    """`2^(g_i - g_j)` of each chunk's pairs `[BH, NC, C, C, 1 | Dk]` where `j <= i` (`j < i` where
    `strict`), else zero."""
    rows = jnp.arange(gc.shape[2])
    causal = ((rows[:, None] > rows[None, :]) if strict else (rows[:, None] >= rows[None, :]))[..., None]
    relative = gc[:, :, :, None, :] - gc[:, :, None, :, :]
    return jnp.where(causal, jnp.exp2(jnp.where(causal, relative, 0)), 0)


def _recurrence_decomp(*operands: jax.Array, stage: str, decay: str, delta_rule: bool,
                       chunk_size: int = 64, uses_pdl: bool = False) -> jax.Array:
    del uses_pdl
    # Matches `rime-ptx/src/codegen/recurrence/mod.rs`:
    # operands = (op0 [BH, T, Dk], op1 [BH, T_or_NC*Dk, Bv], g [BH, NC, C[, Dk]], [beta [BH, NC, C]])
    op0, op1, g = operands[0], operands[1], operands[2]
    bh, seq, dk = op0.shape
    bv = op1.shape[2]
    nchunks = seq // chunk_size
    c0 = op0.astype(jnp.float32).reshape(bh, nchunks, chunk_size, dk)
    gc = g.astype(jnp.float32)
    if stage == "intra_chunk_solve":
        # Each chunk's `(I + A)^-1`, `A` strictly lower `A[r, c] = beta_r sum_d K[r, d] K[c, d] 2^(g[r, d] -
        # g[c, d])` (rime-ptx `recurrence/mod.rs`'s solve, fla's `solve_tril`), in at least fp32.
        # A key dimension's decay inside the keys' sum, its relative exponent each pair's; a head's (or
        # none) a factor of each pair's whole product, taken after it.
        work = jnp.promote_types(op0.dtype, jnp.float32)
        keys = _chunks(op0, nchunks, work)
        if decay == "per_key_dim":
            gram = jnp.sum(keys[:, :, :, None, :] * keys[:, :, None, :, :]
                           * _causal_decays(g.astype(work), strict=True), axis=-1)
        else:
            decays = (jnp.zeros((*keys.shape[:3], 1), work) if decay == "none"
                      else g.astype(work)[..., None])
            gram = jnp.einsum("bctk,bcsk->bcts", keys, keys) * _causal_decays(decays, strict=True)[..., 0]
        if delta_rule:  # Each row's write gate, `[BH, NC, C]`.
            gram = gram * operands[3].astype(work)[..., None]
        # The unit-diagonal solve reads the strictly lower `A` alone, the diagonal ones its own.
        eye = jnp.broadcast_to(jnp.eye(chunk_size, dtype=work), gram.shape)
        return jax.scipy.linalg.solve_triangular(gram, eye, lower=True, unit_diagonal=True)
    if stage == "inter_chunk_state":
        vc = op1.astype(jnp.float32).reshape(bh, nchunks, chunk_size, bv)
        if decay == "per_head":
            g_end = gc[:, :, -1:]
            k_dec = c0 * jnp.exp2(g_end[:, :, :, None] - gc[:, :, :, None])
            c_decay = jnp.exp2(g_end[:, :, 0])[:, :, None, None]
        elif decay == "per_key_dim":
            g_end = gc[:, :, -1:, :]
            k_dec = c0 * jnp.exp2(g_end - gc)
            c_decay = jnp.exp2(g_end[:, :, 0, :])[:, :, :, None]
        else:
            k_dec = c0
            c_decay = jnp.ones((bh, nchunks, 1, 1), dtype=jnp.float32)
        upd = jnp.einsum("bctk,bctv->bckv", k_dec, vc)

        def step_h(h: jax.Array, xs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            d_c, u_c = xs
            h_next = h * d_c + u_c
            return h_next, h_next

        _, states = lax.scan(step_h, jnp.zeros((bh, dk, bv), jnp.float32),
                             (c_decay.swapaxes(0, 1), upd.swapaxes(0, 1)))
        return states.swapaxes(0, 1)
    # chunk_output: op0 = Q [BH, T, Dk], op1 = H_in [BH, NC*Dk, Bv] -> [BH, NC, C, Bv]
    h_in = op1.astype(jnp.float32).reshape(bh, nchunks, dk, bv)
    if decay == "per_head":
        q_dec = c0 * jnp.exp2(gc[:, :, :, None])
    elif decay == "per_key_dim":
        q_dec = c0 * jnp.exp2(gc)
    else:
        q_dec = c0
    return jnp.einsum("bctk,bckv->bctv", q_dec, h_in)


def recurrence(*operands: jax.Array, stage: str = "inter_chunk_state", decay: str = "per_head",
               delta_rule: bool = True, chunk_size: int = 64, uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.recurrence` chunked forward stage."""
    return _emit(
        "rime.recurrence", _recurrence_decomp, *operands,
        stage=stage, decay=decay, delta_rule=delta_rule, chunk_size=chunk_size, uses_pdl=uses_pdl)


def _recurrence_bwd_decomp(*operands: jax.Array, decay: str, delta_rule: bool, has_skip: bool,
                           has_state_in: bool, has_state_out: bool, num_heads: int,
                           accurate: bool, uses_pdl: bool) -> tuple[jax.Array, ...]:
    del has_state_in, accurate, uses_pdl
    q, k, v, dout, h_states = operands[:5]
    bh, _seq, dk = q.shape
    dv = v.shape[2]
    (dh_opt, g_opt, b_opt, s_opt), _ = _take_optional(
        operands, 5, has_state_out, decay != "none", delta_rule, has_skip)
    dh_final = (dh_opt.reshape(bh, dk, dv).astype(jnp.float32)
                if dh_opt is not None else jnp.zeros((bh, dk, dv), jnp.float32))
    g = g_opt.astype(jnp.float32) if g_opt is not None else None
    beta = b_opt.astype(jnp.float32) if b_opt is not None else None
    skip = s_opt.astype(jnp.float32) if s_opt is not None else None
    skip_bh = jnp.tile(skip, bh // num_heads) if skip is not None else None
    h0 = h_states[:, 0].reshape(bh, dk, dv).astype(jnp.float32)

    def fwd_all(qi: jax.Array, ki: jax.Array, vi: jax.Array, h0i: jax.Array,
                gi: jax.Array | None, bi: jax.Array | None,
                si: jax.Array | None) -> tuple[jax.Array, jax.Array]:
        return _recurrent_seq_f32(qi, ki, vi, gi, bi, si, h0i, decay=decay, delta_rule=delta_rule)

    _, vjp_fn = jax.vjp(fwd_all, q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32),
                        h0, g, beta, skip_bh)
    dq, dk_out, dv_out, dh0, dg, dbeta, dskip = vjp_fn((dout.astype(jnp.float32), dh_final))
    rets: list[jax.Array] = [dq.astype(q.dtype), dk_out.astype(k.dtype), dv_out.astype(v.dtype)]
    if has_state_out:
        rets.append(dh0.reshape(bh, dk * dv))
    if dg is not None:
        rets.append(dg)
    if dbeta is not None:
        rets.append(dbeta)
    if dskip is not None:
        rets.append(dskip)
    return tuple(rets)


def recurrence_bwd(q: jax.Array, k: jax.Array, v: jax.Array, dout: jax.Array,
                   h_states: jax.Array, *extra: jax.Array, decay: str = "per_head",
                   delta_rule: bool = True, has_skip: bool = False, has_state_in: bool = True,
                   has_state_out: bool = False, num_heads: int = 1, accurate: bool = False,
                   uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.recurrence_bwd` reverse recurrent backward."""
    return _emit(
        "rime.recurrence_bwd", _recurrence_bwd_decomp, q, k, v, dout, h_states, *extra,
        decay=decay, delta_rule=delta_rule, has_skip=has_skip, has_state_in=has_state_in,
        has_state_out=has_state_out, num_heads=num_heads, accurate=accurate, uses_pdl=uses_pdl)


def _chunk_bwd_dq_dh_decomp(*operands: jax.Array, decay: str, delta_rule: bool,
                            has_state_out: bool, requested_chunk_size: int,
                            requested_value_block: int, accurate: bool,
                            uses_pdl: bool) -> tuple[jax.Array, ...]:
    """`rime.recurrence_chunk_bwd_dq_dh`'s reverse carry of the state's adjoint over the chunks (rime-ptx
    `chunk_bwd.rs`, fla's `chunk_gated_delta_rule_bwd_dhu`), from the last chunk: each chunk's adjoint of
    the state it leaves `dH_{c+1}` (`[BH, NC, Dk, Dv]`), the first's entry adjoint `dH_0`, and the adjoint
    of each token's corrected value `dV_new = S^T dO + K_dec dH_{c+1}` (`S` the chunk's causal decayed
    scores, `K_dec = K 2^(g_end - g)`), each chunk's carry `dH_c = 2^g_end dH_{c+1} + Q_dec^T dO`, less
    `W^T dV_new` under the delta rule (`V_new = U - W H_c`); in at least fp32."""
    del requested_value_block, accurate, uses_pdl
    q, k, dout = operands[:3]
    work = jnp.promote_types(q.dtype, jnp.float32)
    bh, seq, dk = q.shape
    dv = dout.shape[2]
    nchunks = seq // (requested_chunk_size if requested_chunk_size > 0 else 64)
    (w_wy, g_opt, dh_opt), _ = _take_optional(operands, 3, delta_rule, decay != "none", has_state_out)
    qc, kc, doc = (_chunks(x, nchunks, work) for x in (q, k, dout))
    wc = _chunks(w_wy, nchunks, work) if w_wy is not None else jnp.zeros_like(kc)
    gc = _chunk_decays(g_opt, decay, nchunks, work, qc.shape[:3])
    scores = jnp.sum(qc[:, :, :, None, :] * kc[:, :, None, :, :] * _causal_decays(gc), axis=-1)
    g_end = gc[:, :, -1]
    k_dec = kc * jnp.exp2(g_end[:, :, None] - gc)
    q_dec = qc * jnp.exp2(gc)
    dh_final = dh_opt.astype(work) if dh_opt is not None else jnp.zeros((bh, dk, dv), work)

    def rev_chunk(dh: jax.Array, xs: tuple[jax.Array, ...]) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        s_c, q_c, k_c, do_c, w_c, end = xs
        dcorrected = jnp.einsum("bij,biv->bjv", s_c, do_c) + jnp.einsum("bjk,bkv->bjv", k_c, dh)
        dh_prev = dh * jnp.exp2(end)[:, :, None] + jnp.einsum("bik,biv->bkv", q_c, do_c)
        if delta_rule:
            dh_prev = dh_prev - jnp.einsum("bjk,bjv->bkv", w_c, dcorrected)
        return dh_prev, (dh, dcorrected)

    dh0, (dh_chunks, dv_chunks) = lax.scan(rev_chunk, dh_final, tuple(
        jnp.swapaxes(x, 0, 1) for x in (scores, q_dec, k_dec, doc, wc, g_end)), reverse=True)
    dh_chunks = jnp.swapaxes(dh_chunks, 0, 1)
    dcorrected = jnp.swapaxes(dv_chunks, 0, 1).reshape(bh, seq, dv).astype(dout.dtype)
    return dh_chunks, dh0, dcorrected


def recurrence_chunk_bwd_dq_dh(
    q: jax.Array, k: jax.Array, dout: jax.Array, *rest: jax.Array,
    decay: str = "per_head", delta_rule: bool = True, has_state_out: bool = False,
    requested_chunk_size: int = 0, requested_value_block: int = 0,
    accurate: bool = False, uses_pdl: bool = False,
) -> tuple[jax.Array, ...]:
    """Emit `rime.recurrence_chunk_bwd_dq_dh`."""
    return _emit(
        "rime.recurrence_chunk_bwd_dq_dh", _chunk_bwd_dq_dh_decomp, q, k, dout, *rest,
        decay=decay, delta_rule=delta_rule, has_state_out=has_state_out,
        requested_chunk_size=int(requested_chunk_size),
        requested_value_block=int(requested_value_block),
        accurate=accurate, uses_pdl=uses_pdl,
    )


def _chunk_bwd_wy_key_decomp(*operands: jax.Array, decay: str, delta_rule: bool,
                             requested_chunk_size: int, requested_value_block: int,
                             accurate: bool, uses_pdl: bool) -> tuple[jax.Array, ...]:
    """`rime.recurrence_chunk_bwd_wy_key`'s gradients a chunk at a time (rime-ptx `chunk_bwd.rs`, fla's
    `chunk_bwd_dqkwg`), of the queries, keys, corrected values `V_new`, the output's cotangent, each chunk's
    exit state `H_{c+1}` (the first entering a zero state), its adjoint, and under the delta rule `dV_new`
    (`chunk_bwd_dq_dh`'s), then the decay where there is one:
    `dQ` and `dK` through the entry state and the chunk's causal decayed scores `dS = dO V_new^T`, `dW =
    -dV_new H_c^T` under the delta rule, and the decay's `dG`, the gradient of the cumulative base-2 log
    decay, `ln 2 (Q dQ - K dK)` with the chunk's end's term on its last row; in at least fp32."""
    del requested_chunk_size, requested_value_block, accurate, uses_pdl
    q, k, corrected, dout, h_chunks, dh_chunks = operands[:6]
    (dcorrected, g_opt), _ = _take_optional(operands, 6, delta_rule, decay != "none")
    work = jnp.promote_types(q.dtype, jnp.float32)
    bh, seq, dk = q.shape
    nchunks = h_chunks.shape[1]
    qc, kc, vc, doc = (_chunks(x, nchunks, work) for x in (q, k, corrected, dout))
    gc = _chunk_decays(g_opt, decay, nchunks, work, qc.shape[:3])
    h_in = jnp.concatenate([jnp.zeros_like(h_chunks[:, :1]), h_chunks[:, :-1]], axis=1).astype(work)
    dh = dh_chunks.astype(work)
    g_end = gc[:, :, -1:]
    within = _causal_decays(gc)
    ds = jnp.einsum("bctv,bcsv->bcts", doc, vc)
    dk_inter = jnp.einsum("bcsv,bckv->bcsk", vc, dh) * jnp.exp2(g_end - gc)
    dq = (jnp.einsum("bctv,bckv->bctk", doc, h_in) * jnp.exp2(gc)
          + jnp.sum(ds[..., None] * kc[:, :, None] * within, axis=3))
    dk_out = dk_inter + jnp.sum(ds[..., None] * qc[:, :, :, None] * within, axis=2)
    rets = [dq.reshape(bh, seq, dk).astype(q.dtype), dk_out.reshape(bh, seq, dk).astype(k.dtype)]
    if dcorrected is not None:
        dw = -jnp.einsum("bctv,bckv->bctk", _chunks(dcorrected, nchunks, work), h_in)
        rets.append(dw.reshape(bh, seq, dk).astype(k.dtype))
    if decay != "none":
        end = jnp.sum(kc * dk_inter, axis=2) + jnp.sum(h_in * dh, axis=-1) * jnp.exp2(g_end[:, :, 0])
        last = (jnp.arange(qc.shape[2]) == qc.shape[2] - 1)[:, None]
        terms = qc * dq - kc * dk_out + jnp.where(last, end[:, :, None, :], 0)
        dg = math.log(2.0) * (jnp.sum(terms, axis=-1) if decay == "per_head" else terms)
        rets.append(dg.reshape(bh, seq, *dg.shape[3:]))
    return tuple(rets)


def recurrence_chunk_bwd_wy_key(*operands: jax.Array, decay: str = "per_head",
                                delta_rule: bool = True, requested_chunk_size: int = 0,
                                requested_value_block: int = 0, accurate: bool = False,
                                uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.recurrence_chunk_bwd_wy_key`."""
    return _emit("rime.recurrence_chunk_bwd_wy_key", _chunk_bwd_wy_key_decomp, *operands, decay=decay,
                 delta_rule=delta_rule, requested_chunk_size=requested_chunk_size,
                 requested_value_block=requested_value_block, accurate=accurate, uses_pdl=uses_pdl)


type ConvPieces = tuple[tuple[int, int, str], ...]
"""A conv's pieces, its channels in order: each one's width, its normalized heads' width (zero: not
normalized) and its output's dtype name, as `rime.depthwise_conv1d_fwd` writes them, each a result of its
own (a delta rule's queries, keys and values)."""


def whole_conv(x: jax.Array) -> ConvPieces:
    """One plain piece of every channel of `x [B, T, C]`, in its dtype."""
    return ((x.shape[-1], 0, jnp.dtype(x.dtype).name),)


def _conv_meaning(x: jax.Array, w: jax.Array, bias: jax.Array | None, state_in: jax.Array | None,
                  valid: jax.Array | None, documents: jax.Array | None, *, pieces: ConvPieces, has_silu: bool,
                  norm_eps: float) -> tuple[list[jax.Array], jax.Array]:
    """The conv's meaning, Dew's XLA conv's (`short_conv.xla_conv1d`, the one statement of its arithmetic):
    each piece's output and the state out `[B, W - 1, C]`, `state_in` convolved as the row's tokens before its
    first, of its first document (zero without one), `valid` and `documents` `[B, T]`. A conv whose pieces
    differ in dtype is computed in float32 (at least) and each rounded once to its own."""
    from dew.nn.kernels.short_conv import xla_conv1d

    hist = w.shape[1] - 1
    prefix = (jnp.zeros((x.shape[0], hist, x.shape[2]), x.dtype) if state_in is None
              else state_in.astype(x.dtype))
    full = jnp.concatenate([prefix, x], axis=1)
    if state_in is not None:
        x = full
        valid = None if valid is None else jnp.concatenate([jnp.ones_like(valid[:, :hist]), valid], axis=1)
        documents = None if documents is None else jnp.concatenate(
            [jnp.repeat(documents[:, :1], hist, axis=1), documents], axis=1)
    dtypes = {jnp.dtype(dtype) for _, _, dtype in pieces}
    common = dtypes.pop() if len(dtypes) == 1 else jnp.promote_types(x.dtype, jnp.float32)
    outputs = xla_conv1d(x, w, has_silu, bias, valid=None if valid is None else valid != 0,
                         segments=documents, parts=tuple((width, head or None) for width, head, _ in pieces),
                         dtype=common, eps=norm_eps)
    held = 0 if state_in is None else hist
    return ([piece[:, held:].astype(dtype) for piece, (_, _, dtype) in zip(outputs, pieces, strict=True)],
            full[:, full.shape[1] - hist:])


def _depthwise_conv1d_fwd_decomp(*operands: jax.Array, pieces: ConvPieces, has_bias: bool, has_silu: bool,
                                 has_state_in: bool, has_state_out: bool, has_valid: bool = False,
                                 has_documents: bool = False, norm_eps: float = 1e-6,
                                 piece_heads: tuple[int, ...] | None = None, accurate: bool,
                                 uses_pdl: bool) -> CompositeOut:
    del accurate, uses_pdl, piece_heads
    x, w = operands[:2]
    (bias, state_in, valid, documents), _ = _take_optional(
        operands, 2, has_bias, has_state_in, has_valid, has_documents)
    outputs, state_out = _conv_meaning(x, w, bias, state_in, valid, documents, pieces=pieces,
                                       has_silu=has_silu, norm_eps=norm_eps)
    if has_state_out:
        return (*outputs, state_out)
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


@functools.cache
def _conv_fwd_of(pieces: ConvPieces) -> Callable[..., CompositeOut]:
    """`_depthwise_conv1d_fwd_decomp` of one conv's pieces: one function a conv, so a plan (`common._plan_of`)
    and a trace each key it once."""
    return functools.partial(_depthwise_conv1d_fwd_decomp, pieces=pieces)


def _conv_attrs(pieces: ConvPieces, x: jax.Array, valid: jax.Array | None, documents: jax.Array | None,
                norm_eps: float) -> dict[str, AttrInput]:
    """A conv's attributes past a plain one's (`rime.depthwise_conv1d_*`): its pieces' heads where it has more
    than one plain piece, its masks, its norm's epsilon where a piece normalizes."""
    plain = pieces == whole_conv(x)
    return {"piece_heads": None if plain else tuple(head for _, head, _ in pieces),
            "has_valid": valid is not None or None, "has_documents": documents is not None or None,
            "norm_eps": norm_eps if any(head for _, head, _ in pieces) else None}


def depthwise_conv1d_fwd(x: jax.Array, weight: jax.Array, *, bias: jax.Array | None = None,
                         state_in: jax.Array | None = None, valid: jax.Array | None = None,
                         documents: jax.Array | None = None, pieces: ConvPieces | None = None,
                         has_silu: bool = False, has_state_out: bool = False, norm_eps: float = 1e-6,
                         accurate: bool = False, uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.depthwise_conv1d_fwd` over `[B, T, C]` with `[C, W]` taps and a `[C]` bias as they are held
    (fp32 or 16-bit, widened in the launch): each piece's output (one plain piece of every channel where
    `pieces` names none; `ConvPieces`), then `state_out` where asked; `valid` and `documents` `[B, T]`
    int32."""
    pieces = whole_conv(x) if pieces is None else pieces
    ops = [a for a in (x, weight, bias, state_in, valid, documents) if a is not None]
    return _emit("rime.depthwise_conv1d_fwd", _conv_fwd_of(pieces), *ops, has_bias=bias is not None,
                 has_silu=has_silu, has_state_in=state_in is not None, has_state_out=has_state_out,
                 accurate=accurate, uses_pdl=uses_pdl,
                 **_conv_attrs(pieces, x, valid, documents, norm_eps))


def _depthwise_conv1d_bwd_decomp(*operands: jax.Array, pieces: ConvPieces, has_bias: bool, has_silu: bool,
                                 has_state_in: bool, has_state_out: bool, has_valid: bool = False,
                                 has_documents: bool = False, norm_eps: float = 1e-6,
                                 piece_heads: tuple[int, ...] | None = None, accurate: bool,
                                 uses_pdl: bool) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl, piece_heads
    x, w = operands[:2]
    dys = operands[2:2 + len(pieces)]
    (bias, state_in, dstate_out, valid, documents), _ = _take_optional(
        operands, 2 + len(pieces), has_bias, has_state_in, has_state_out, has_valid, has_documents)

    def conv(xi: jax.Array, wi: jax.Array, bi: jax.Array | None,
             si: jax.Array | None) -> tuple[list[jax.Array], jax.Array]:
        return _conv_meaning(xi, wi, bi, si, valid, documents, pieces=pieces, has_silu=has_silu,
                             norm_eps=norm_eps)

    # The gradients as the kernel writes them: each summed in float32 at the conv's own arithmetic, which
    # reads every input at least in float32, and rounded once to its operand's dtype (the input's and the
    # state's to the input's, the taps' and the bias's to their own), as the launch's formal returns state.
    wide = (x.astype(jnp.float32), w.astype(jnp.float32), None if bias is None else bias.astype(jnp.float32),
            None if state_in is None else state_in.astype(jnp.float32))
    (outputs, state_out), pulled = jax.vjp(conv, *wide)
    state_cotangent = jnp.zeros_like(state_out) if dstate_out is None else dstate_out.astype(state_out.dtype)
    dx, dw, db, dsin = pulled(([dy.astype(out.dtype) for dy, out in zip(dys, outputs, strict=True)],
                               state_cotangent))
    dsin = None if state_in is None else dsin.astype(x.dtype)
    grads = (dx.astype(x.dtype), dw.astype(w.dtype), None if bias is None else db.astype(bias.dtype), dsin)
    return tuple(grad for grad in grads if grad is not None)


@functools.cache
def _conv_bwd_of(pieces: ConvPieces) -> Callable[..., tuple[jax.Array, ...]]:
    """`_depthwise_conv1d_bwd_decomp` of one conv's pieces (`_conv_fwd_of`'s reason)."""
    return functools.partial(_depthwise_conv1d_bwd_decomp, pieces=pieces)


def depthwise_conv1d_bwd(x: jax.Array, weight: jax.Array, dy: jax.Array | Sequence[jax.Array], *,
                         bias: jax.Array | None = None, state_in: jax.Array | None = None,
                         d_state_out: jax.Array | None = None, valid: jax.Array | None = None,
                         documents: jax.Array | None = None, pieces: ConvPieces | None = None,
                         has_silu: bool = False, norm_eps: float = 1e-6, accurate: bool = False,
                         uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.depthwise_conv1d_bwd` returning `(dx, dw, [db], [dstate_in])`, `dx` and `dstate_in` in
    `x`'s dtype and `dw` and `db` in the taps' and bias's own, each summed in float32 and rounded once, from
    each piece's output gradient `dy` (one, or a sequence a piece) in its output's dtype
    (`depthwise_conv1d_fwd`'s)."""
    pieces = whole_conv(x) if pieces is None else pieces
    dys = [dy] if isinstance(dy, jax.Array) else list(dy)
    ops = [a for a in (x, weight, *dys, bias, state_in, d_state_out, valid, documents) if a is not None]
    return _emit("rime.depthwise_conv1d_bwd", _conv_bwd_of(pieces), *ops, has_bias=bias is not None,
                 has_silu=has_silu, has_state_in=state_in is not None, has_state_out=d_state_out is not None,
                 accurate=accurate, uses_pdl=uses_pdl,
                 **_conv_attrs(pieces, x, valid, documents, norm_eps))
