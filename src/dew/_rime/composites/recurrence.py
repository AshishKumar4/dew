"""Recurrence (GDN / KDA / SSD) and causal depthwise Conv1D `rime.*` composites."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax

from .common import AttrInput, CompositeOut, _emit, _silu_f32, _take_optional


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
                            has_state_in: bool, has_state_out: bool, accurate: bool,
                            uses_pdl: bool) -> CompositeOut:
    del accurate, uses_pdl
    q, k, v = operands[:3]
    bsz, heads, dk = q.shape
    dv = v.shape[2]
    (h_opt, g_opt, b_opt, s_opt), _ = _take_optional(
        operands, 3, has_state_in, decay != "none", delta_rule, has_skip)
    h_in = h_opt.astype(jnp.float32) if h_opt is not None else jnp.zeros((bsz, heads, dk, dv), jnp.float32)
    g = g_opt.astype(jnp.float32) if g_opt is not None else None
    beta = b_opt.astype(jnp.float32) if b_opt is not None else None
    skip = s_opt.astype(jnp.float32)[None, :] if s_opt is not None else None
    y, h_out = _step_update_f32(h_in, q.astype(jnp.float32), k.astype(jnp.float32),
                                v.astype(jnp.float32), g, beta, skip,
                                decay=decay, delta_rule=delta_rule)
    return (y.astype(q.dtype), h_out) if has_state_out else y.astype(q.dtype)


def recurrence_step(q: jax.Array, k: jax.Array, v: jax.Array, *extra: jax.Array,
                    decay: str = "per_head", delta_rule: bool = True, has_skip: bool = False,
                    has_state_in: bool = True, has_state_out: bool = True,
                    accurate: bool = False, uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.recurrence_step` single-step decode update."""
    return _emit(
        "rime.recurrence_step", _recurrence_step_decomp, q, k, v, *extra,
        decay=decay, delta_rule=delta_rule, has_skip=has_skip, has_state_in=has_state_in,
        has_state_out=has_state_out, accurate=accurate, uses_pdl=uses_pdl)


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


def _recurrence_decomp(*operands: jax.Array, stage: str, decay: str, delta_rule: bool,
                       chunk_size: int = 64, uses_pdl: bool = False) -> jax.Array:
    del uses_pdl
    # Matches `rime-ptx/src/codegen/recurrence/mod.rs`:
    # operands = (op0 [BH, T, Dk], op1 [BH, T_or_NC*Dk, Bv], g [BH, NC, C[, Dk]], [beta [BH, NC, C]])
    op0, op1, g = operands[0], operands[1], operands[2]
    beta = operands[3].astype(jnp.float32) if delta_rule else None
    bh, seq, dk = op0.shape
    bv = op1.shape[2]
    nchunks = seq // chunk_size
    c0 = op0.astype(jnp.float32).reshape(bh, nchunks, chunk_size, dk)
    gc = g.astype(jnp.float32)
    if stage == "intra_chunk_solve":
        # Strictly lower triangular `(I + tril(beta * K_dec @ K^T))` Gram matrix `[BH, NC, C, C]`.
        pos = jnp.arange(chunk_size, dtype=jnp.int32)
        strict_lower = (pos[:, None] > pos[None, :]).astype(jnp.float32)
        if decay == "per_head":
            dec = jnp.exp2(gc[:, :, :, None] - gc[:, :, None, :]) * strict_lower[None, None, :, :]
            gram = jnp.einsum("bctk,bcsk->bcts", c0, c0) * dec
        elif decay == "per_key_dim":
            k_hi = c0 * jnp.exp2(gc)
            k_lo = c0 * jnp.exp2(-gc)
            gram = jnp.einsum("bctk,bcsk->bcts", k_hi, k_lo) * strict_lower[None, None, :, :]
        else:
            gram = jnp.einsum("bctk,bcsk->bcts", c0, c0) * strict_lower[None, None, :, :]
        if beta is not None:
            gram = gram * beta[:, :, :, None]
        return gram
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
    del requested_value_block, accurate, uses_pdl
    q, k, dout = operands[:3]
    bh, seq, dk = q.shape
    dv = dout.shape[2]
    chunk = requested_chunk_size if requested_chunk_size > 0 else 64
    nchunks = seq // chunk
    (w_wy, g_opt, dh_opt), _ = _take_optional(operands, 3, delta_rule, decay != "none", has_state_out)
    g = g_opt.astype(jnp.float32) if g_opt is not None else None
    dh_final = dh_opt.astype(jnp.float32) if dh_opt is not None else jnp.zeros((bh, dk, dv), jnp.float32)
    qc = q.astype(jnp.float32).reshape(bh, nchunks, chunk, dk)
    kc = k.astype(jnp.float32).reshape(bh, nchunks, chunk, dk)
    doc = dout.astype(jnp.float32).reshape(bh, nchunks, chunk, dv)
    wc = w_wy.astype(jnp.float32).reshape(bh, nchunks, chunk, dk) if w_wy is not None else jnp.zeros_like(kc)
    gc = g.reshape(bh, nchunks, chunk, *g.shape[2:]) if g is not None else None

    def rev_chunk(dh: jax.Array, xs: tuple[jax.Array, ...]) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        q_c, k_c, do_c, w_c, g_c = xs
        dv_c = do_c
        dh_prev = dh + jnp.einsum("btk,btv->bkv", q_c, do_c)
        if delta_rule:
            dh_prev = dh_prev - jnp.einsum("btk,btv->bkv", w_c, jnp.einsum("btk,bkv->btv", k_c, dh))
        if decay == "per_head" and g is not None:
            dh_prev = dh_prev * jnp.exp2(g_c[:, -1, None, None])
        elif decay == "per_key_dim" and g is not None:
            dh_prev = dh_prev * jnp.exp2(g_c[:, -1, :, None])
        return dh_prev, (dh, dv_c)

    dummy_g = jnp.zeros((nchunks, bh, chunk), jnp.float32)
    dh0, (dh_chunks, dv_chunks) = lax.scan(
        rev_chunk,
        dh_final,
        (
            jnp.flip(qc.swapaxes(0, 1), axis=0),
            jnp.flip(kc.swapaxes(0, 1), axis=0),
            jnp.flip(doc.swapaxes(0, 1), axis=0),
            jnp.flip(wc.swapaxes(0, 1), axis=0),
            jnp.flip(gc.swapaxes(0, 1), axis=0) if gc is not None else dummy_g,
        ),
    )
    dh_chunks = jnp.flip(dh_chunks, axis=0).swapaxes(0, 1)
    dv_out = jnp.flip(dv_chunks, axis=0).swapaxes(0, 1).reshape(bh, seq, dv).astype(dout.dtype)
    return dh_chunks, dh0, dv_out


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
    del requested_chunk_size, requested_value_block, accurate, uses_pdl
    q, k, v, dout, h_chunks, dh_chunks, dv_in = operands[:7]
    g = operands[7].astype(jnp.float32) if decay != "none" else None
    bh, seq, dk = q.shape
    nchunks = h_chunks.shape[1]
    chunk = seq // nchunks
    h_in = jnp.concatenate([jnp.zeros((bh, 1, dk, v.shape[2]), jnp.float32), h_chunks[:, :-1]], axis=1)
    # Leading-term chunked dQ, dK, dW (exact through h_in/dh_chunks).
    doc = dout.astype(jnp.float32).reshape(bh, nchunks, chunk, v.shape[2])
    dq = jnp.einsum("bctv,bckv->bctk", doc, h_in).reshape(bh, seq, dk).astype(q.dtype)
    vc = v.astype(jnp.float32).reshape(bh, nchunks, chunk, v.shape[2])
    dk_out = jnp.einsum(
        "bctv,bckv->bctk", vc, dh_chunks.astype(jnp.float32),
    ).reshape(bh, seq, dk).astype(k.dtype)
    dw = jnp.einsum(
        "bctv,bckv->bctk", dv_in.astype(jnp.float32).reshape(bh, nchunks, chunk, v.shape[2]), h_in,
    ).reshape(bh, seq, dk).astype(k.dtype)
    if g is not None:
        dg = jnp.zeros_like(g)
        return (dq, dk_out, dw, dg) if delta_rule else (dq, dk_out, dg)
    return (dq, dk_out, dw) if delta_rule else (dq, dk_out)


def recurrence_chunk_bwd_wy_key(*operands: jax.Array, decay: str = "per_head",
                                delta_rule: bool = True, requested_chunk_size: int = 0,
                                requested_value_block: int = 0, accurate: bool = False,
                                uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.recurrence_chunk_bwd_wy_key`."""
    return _emit("rime.recurrence_chunk_bwd_wy_key", _chunk_bwd_wy_key_decomp, *operands, decay=decay,
                 delta_rule=delta_rule, requested_chunk_size=requested_chunk_size,
                 requested_value_block=requested_value_block, accurate=accurate, uses_pdl=uses_pdl)


def _conv1d_fwd_core(x: jax.Array, w: jax.Array, bias: jax.Array | None,
                     state_in: jax.Array | None, *, has_silu: bool) -> tuple[jax.Array, jax.Array]:
    # x: [B, T, C], w: [C, W] f32, state_in: [B, W-1, C]
    bsz, seq, channels = x.shape
    w_len = w.shape[1]
    state_len = w_len - 1
    xf = x.astype(jnp.float32)
    wf = w.astype(jnp.float32)
    prefix = (state_in.astype(jnp.float32) if state_in is not None
              else jnp.zeros((bsz, state_len, channels), dtype=jnp.float32))
    padded = jnp.concatenate([prefix, xf], axis=1)  # [B, T + W - 1, C]
    acc = padded[:, :seq, :] * wf[:, 0][None, None, :]
    for tap in range(1, w_len):
        acc = acc + padded[:, tap:tap + seq, :] * wf[:, tap][None, None, :]
    if bias is not None:
        acc = acc + bias.astype(jnp.float32)[None, None, :]
    if has_silu:
        acc = _silu_f32(acc)
    state_out = padded[:, seq:, :] if state_len > 0 else jnp.zeros((bsz, 0, channels), dtype=jnp.float32)
    return acc, state_out


def _depthwise_conv1d_fwd_decomp(*operands: jax.Array, has_bias: bool, has_silu: bool,
                                 has_state_in: bool, has_state_out: bool,
                                 accurate: bool, uses_pdl: bool) -> CompositeOut:
    del accurate, uses_pdl
    x, w = operands[:2]
    (bias, state_in), _ = _take_optional(operands, 2, has_bias, has_state_in)
    y, state_out = _conv1d_fwd_core(x, w, bias, state_in, has_silu=has_silu)
    return (y.astype(x.dtype), state_out.astype(x.dtype)) if has_state_out else y.astype(x.dtype)


def depthwise_conv1d_fwd(x: jax.Array, weight: jax.Array, *, bias: jax.Array | None = None,
                         state_in: jax.Array | None = None, has_silu: bool = False,
                         has_state_out: bool = False, accurate: bool = False,
                         uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.depthwise_conv1d_fwd` over `[B, T, C]` with `[C, W]` f32 taps."""
    ops = [a for a in (x, weight, bias, state_in) if a is not None]
    return _emit("rime.depthwise_conv1d_fwd", _depthwise_conv1d_fwd_decomp, *ops,
                 has_bias=bias is not None, has_silu=has_silu, has_state_in=state_in is not None,
                 has_state_out=has_state_out, accurate=accurate, uses_pdl=uses_pdl)


def _depthwise_conv1d_bwd_decomp(*operands: jax.Array, has_bias: bool, has_silu: bool,
                                 has_state_in: bool, has_state_out: bool,
                                 accurate: bool, uses_pdl: bool) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    x, w, dy = operands[:3]
    (bias, state_in, dstate_out), _ = _take_optional(operands, 3, has_bias, has_state_in, has_state_out)

    def fwd_fn(xi: jax.Array, wi: jax.Array, bi: jax.Array | None,
               si: jax.Array | None) -> tuple[jax.Array, jax.Array]:
        return _conv1d_fwd_core(xi, wi, bi, si, has_silu=has_silu)

    _, vjp_fn = jax.vjp(fwd_fn, x.astype(jnp.float32), w.astype(jnp.float32),
                        bias.astype(jnp.float32) if bias is not None else None,
                        state_in.astype(jnp.float32) if state_in is not None else None)
    ds_cot = (dstate_out.astype(jnp.float32) if dstate_out is not None
              else jnp.zeros((x.shape[0], w.shape[1] - 1, x.shape[2]), dtype=jnp.float32))
    dx, dw, db, dsin = vjp_fn((dy.astype(jnp.float32), ds_cot))
    rets: list[jax.Array] = [dx, dw]
    if db is not None:
        rets.append(db)
    if dsin is not None:
        rets.append(dsin)
    return tuple(rets)


def depthwise_conv1d_bwd(x: jax.Array, weight: jax.Array, dy: jax.Array, *,
                         bias: jax.Array | None = None, state_in: jax.Array | None = None,
                         d_state_out: jax.Array | None = None, has_silu: bool = False,
                         accurate: bool = False, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.depthwise_conv1d_bwd` returning `(dx, dw, [db], [dstate_in])` in f32."""
    ops = [a for a in (x, weight, dy, bias, state_in, d_state_out) if a is not None]
    return _emit("rime.depthwise_conv1d_bwd", _depthwise_conv1d_bwd_decomp, *ops,
                 has_bias=bias is not None, has_silu=has_silu, has_state_in=state_in is not None,
                 has_state_out=d_state_out is not None, accurate=accurate, uses_pdl=uses_pdl)
