"""Vocab-tiled distillation forward/backward kernels for `dew.objectives.lm.chunked`."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.custom_derivatives import zero_from_primal

from dew.nn.categorical import (
    TokenGate,
    entropy,
    kl_divergence,
    label_logit,
    label_terms,
    rescaled,
    target_loss,
    token_gate,
)
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed
from dew.nn.precision import added_to, at_least_fp32, capped_logits, rounded_operand
from dew.nn.programs import narrower


def _distill_tile_terms(states, matrix, labels, first: int | jax.Array, cap, columns,
                        precision: jax.lax.PrecisionLike, excluded, work, *, predict: bool,
                        unit_temp: bool):
    """One vocabulary tile's logits (at least `work`) and row terms `(target, peak, mass, rest, best)`
    for distillation, reusing `linear_ce.head_terms` on plain bf16 GPU heads."""
    from .chunked import _plain_bf16_head, _row_terms, _whole_logits, _widened, _without

    if unit_temp and _plain_bf16_head(precision, cap, excluded, 1.0, columns):
        from dew.nn.kernels.templates.gemm import linear_ce

        stored = linear_ce.head_terms(states, matrix, labels - first, best=predict)
        if stored is not None:
            _, peak, mass, rest, col, held = stored
            logits = held.astype(work)
            target = label_logit(logits, labels - first)
            return logits, target, peak, mass, rest, (
                (peak, col + first) if predict and col is not None else None)
    raw = _whole_logits(states, matrix, precision)
    logits = _without(capped_logits(columns.logits(_widened(raw)), cap), first, excluded)
    picked, _, top, (peak, mass, rest) = _row_terms(logits, predict, labels - first, picked=True)
    return logits, picked, peak, mass, rest, (None if top is None else (top[0], top[1] + first))


def _distill_merge_kl(st_pk, st_ms, tt_pk, tt_ms, kl_sum, s_sum, own, t_safe, s_p, s_m_t,
                      t_p_safe, t_m_safe, tau, kl_work, valid_col, *, unit_temp: bool):
    """Merge one vocabulary tile into the running shift-invariant forward KL accumulators."""
    zero = jnp.zeros((), kl_work)
    if unit_temp:
        s_k, t_k = own.astype(kl_work), t_safe.astype(kl_work)
        st_p_t, st_m_t = s_p.astype(kl_work), s_m_t.astype(kl_work)
        tt_p_t, tt_m_t = t_p_safe.astype(kl_work), t_m_safe.astype(kl_work)
    else:
        s_k = own.astype(kl_work) / tau[:, None]
        t_k = t_safe.astype(kl_work) / tau[:, None]
        st_p_t = jnp.max(s_k, axis=-1)
        st_p_safe = jnp.where(jnp.isfinite(st_p_t), st_p_t, zero)
        st_m_t = jnp.sum(jnp.exp(s_k - st_p_safe[:, None]), axis=-1)
        tt_p_t = jnp.max(t_k, axis=-1)
        tt_p_safe = jnp.where(jnp.isfinite(tt_p_t), tt_p_t, zero)
        tt_m_t = jnp.sum(jnp.exp(t_k - tt_p_safe[:, None]), axis=-1)
    tt_p_ref = jnp.where(jnp.isfinite(tt_p_t), tt_p_t, zero)
    st_p_ref = jnp.where(jnp.isfinite(st_p_t), st_p_t, zero)
    st_m_t = jnp.where(jnp.isfinite(st_p_t), st_m_t, zero)
    tt_m_t = jnp.where(jnp.isfinite(tt_p_t), tt_m_t, zero)
    t_exp = jnp.exp(t_k - tt_p_ref[:, None])
    kl_diff = (t_k - tt_p_ref[:, None]) - (s_k - st_p_ref[:, None])
    kl_tile = jnp.sum(jnp.where(t_exp > 0, t_exp * kl_diff, zero), axis=-1)
    nst_pk, ntt_pk = jnp.maximum(st_pk, st_p_t), jnp.maximum(tt_pk, tt_p_t)
    nst_ms = rescaled(st_pk, st_ms, nst_pk) + rescaled(st_p_t, st_m_t, nst_pk)
    ntt_ms = rescaled(tt_pk, tt_ms, ntt_pk) + rescaled(tt_p_t, tt_m_t, ntt_pk)
    dt1 = jnp.where((tt_ms > 0) & jnp.isfinite(tt_pk), tt_pk - ntt_pk, zero)
    ds1 = jnp.where((st_ms > 0) & jnp.isfinite(st_pk), st_pk - nst_pk, zero)
    dt2 = jnp.where((tt_m_t > 0) & jnp.isfinite(tt_p_t), tt_p_t - ntt_pk, zero)
    ds2 = jnp.where((st_m_t > 0) & jnp.isfinite(st_p_t), st_p_t - nst_pk, zero)
    nkl = (jnp.where(tt_ms > 0, rescaled(tt_pk, kl_sum + (dt1 - ds1) * tt_ms, ntt_pk), zero)
           + jnp.where(tt_m_t > 0, rescaled(tt_p_t, kl_tile + (dt2 - ds2) * tt_m_t, ntt_pk), zero))
    s_valid = s_k if valid_col is None else jnp.where(valid_col[None, :], s_k, zero)
    return nst_pk, nst_ms, ntt_pk, ntt_ms, nkl, s_sum + jnp.sum(s_valid, axis=-1)


def _distill_gate(gate: TokenGate, losses, s_ms, extra, g_idx: int, k_top: int, work):
    """Detached per-token CE gate from the finished vocab-tiled summaries."""
    if gate == "probability":
        return jax.lax.stop_gradient(jnp.exp(-losses.astype(work)))
    if k_top <= 1:
        return jnp.zeros(losses.shape, work)
    scale = jnp.asarray(1.0 / math.log(k_top), work)
    if gate == "entropy_top20":
        return jax.lax.stop_gradient(jnp.clip(entropy(extra[g_idx]).astype(work) * scale, 0.0, 1.0))
    ent = jnp.log(s_ms) - extra[g_idx] / s_ms
    return jax.lax.stop_gradient(jnp.clip(ent.astype(work) * scale, 0.0, 1.0))


def _distill_meaning(tile: tuple[int, int], products: tuple, ref_cap, predict: bool, gate: TokenGate,
                     unit_temp: bool, table_axes: tuple[tuple[str, ...], tuple[str, ...]],
                     ref_axes: tuple[tuple[str, ...], tuple[str, ...]], hidden, table, targets, weights,
                     kept, temperatures, reference, excluded, cap, columns, ref_table, ref_columns):
    """Exact differentiable meaning of tiled distillation over position slices (`_tiled_distillation`)."""
    from .chunked import _gather_axes, _operand_dtype, _over_tiles, _tile_logits, _without

    del unit_temp
    table = _gather_axes(table, table_axes)
    ref_table = _gather_axes(ref_table, ref_axes)
    work, t_work = at_least_fp32(hidden.dtype), at_least_fp32(reference.dtype)
    kl_work = jnp.promote_types(work, temperatures.dtype)
    rows, positions = targets.shape
    per = max(1, min(positions, tile[0] // rows))
    s_op, t_op = _operand_dtype(products[0], work), _operand_dtype(products[1], t_work)
    s_table, t_table = table.astype(work), ref_table.astype(t_op)

    def slice_logits(states, matrix, s_cap, cols, prec, op_dtype):
        raw = _tile_logits(states.reshape(-1, states.shape[-1]).astype(op_dtype),
                           matrix.astype(op_dtype), prec)
        return _without(capped_logits(cols.logits(raw), s_cap).reshape(rows, -1, matrix.shape[0]),
                        0, excluded)

    def read_slice(p_start, p_size):
        s_h = jax.lax.dynamic_slice_in_dim(hidden, p_start, p_size, axis=1)
        t_h = jax.lax.dynamic_slice_in_dim(reference, p_start, p_size, axis=1)
        labels = jax.lax.dynamic_slice_in_dim(targets, p_start, p_size, axis=1)
        kept_h = jax.lax.dynamic_slice_in_dim(kept, p_start, p_size, axis=1)
        over = jax.lax.stop_gradient(jax.lax.dynamic_slice_in_dim(temperatures, p_start, p_size, axis=1))
        own = slice_logits(s_h, s_table, cap, columns, products[0], s_op)
        theirs = slice_logits(t_h, t_table, ref_cap, ref_columns, products[1], t_op)
        losses, log_z = label_terms(own, labels)
        taught = jax.lax.stop_gradient(label_terms(theirs, labels)[0])
        where = (None if excluded is None else
                 (jnp.arange(table.shape[0], dtype=jnp.int32) != excluded)[None, None, :])
        t_fin = jnp.all(jnp.isfinite(theirs) if where is None else
                        jnp.where(where, jnp.isfinite(theirs), jnp.ones((), bool)), axis=-1)
        finite = kept_h & t_fin & jnp.isfinite(taught)
        held = jnp.where(finite[..., None], theirs, _without(jnp.zeros_like(theirs), 0, excluded))
        divergence = kl_divergence(own / over[..., None], held / over[..., None], where=where)
        top = jnp.argmax(own, axis=-1).astype(labels.dtype) if predict else jnp.zeros_like(labels)
        if gate == "none":
            return losses, top, log_z, jnp.where(finite, taught, 0), divergence, finite
        return (losses, top, log_z, jnp.where(finite, taught, 0), divergence,
                token_gate(own, losses, gate, where=where), finite)

    init = (jnp.zeros((rows, positions), work), jnp.zeros_like(targets),
            jnp.zeros((rows, positions), work), jnp.zeros((rows, positions), t_work),
            jnp.zeros((rows, positions), kl_work),
            *((jnp.zeros((rows, positions), work),) if gate != "none" else ()),
            jnp.zeros((rows, positions), bool))

    def step(p_start, carry, p_size):
        weighed = jnp.any(jax.lax.dynamic_slice_in_dim(weights, p_start, p_size, axis=1) != 0)

        def skipped(_):
            z_w = jnp.zeros((rows, p_size), work)
            return (z_w, jnp.zeros((rows, p_size), targets.dtype), z_w,
                    jnp.zeros((rows, p_size), t_work), jnp.zeros((rows, p_size), kl_work),
                    *((z_w,) if gate != "none" else ()),
                    jax.lax.dynamic_slice_in_dim(kept, p_start, p_size, axis=1))

        out = jax.lax.cond(weighed, lambda _: read_slice(p_start, p_size), skipped, None)
        return tuple(jax.lax.dynamic_update_slice_in_dim(acc, part, p_start, axis=1)
                     for acc, part in zip(carry, out, strict=True))

    return _over_tiles(init, positions, per, step)


def _distill_slice_fwd(s_h, t_h, labels, kept_h, tau, s_table, t_table, excluded, cap, columns,
                       ref_cap, ref_columns, products: tuple, vocab_tile: int, work, t_work,
                       kl_work, *, predict: bool, gate: TokenGate, unit_temp: bool):
    """Score one position slice over vocabulary tiles, returning flattened `(outs, norms)`."""
    from .chunked import _over_tiles

    n, vocab = labels.shape[0], s_table.shape[0]
    k_top = min(20, vocab)
    use_top20, use_full_ent = gate == "entropy_top20" and k_top > 1, gate == "entropy_full" and k_top > 1

    def vocab_step(v_first, carry, v_width):
        (s_tgt, s_pk, s_ms, s_rs, t_tgt, t_pk, t_ms, t_fin,
         st_pk, st_ms, tt_pk, tt_ms, kl_sum, s_sum, extra) = carry
        s_m = jax.lax.dynamic_slice_in_dim(s_table, v_first, v_width, axis=0)
        t_m = jax.lax.dynamic_slice_in_dim(t_table, v_first, v_width, axis=0)
        own, s_t, s_p, s_m_t, s_r_t, s_top = _distill_tile_terms(
            s_h, s_m, labels, v_first, cap, columns.sliced(v_first, v_width), products[0], excluded,
            work, predict=predict, unit_temp=unit_temp)
        theirs, t_t, t_p, t_m_t, _, _ = _distill_tile_terms(
            t_h, t_m, labels, v_first, ref_cap, ref_columns.sliced(v_first, v_width), products[1],
            excluded, t_work, predict=False, unit_temp=unit_temp)
        valid_col = (None if excluded is None else
                     jnp.arange(v_width, dtype=jnp.int32) + v_first != excluded)
        tile_fin = (jnp.all(jnp.isfinite(theirs), axis=-1) if valid_col is None else
                    jnp.all(jnp.where(valid_col[None, :], jnp.isfinite(theirs), jnp.ones((), bool)), axis=-1))
        t_clean = jnp.where(jnp.isfinite(theirs), theirs, jnp.zeros((), t_work))
        t_safe = t_clean if valid_col is None else jnp.where(valid_col[None, :], t_clean,
                                                             jnp.asarray(-jnp.inf, t_work))
        s_m_t = jnp.where(jnp.isfinite(s_p), s_m_t, jnp.zeros((), work))
        s_r_t = jnp.where(jnp.isfinite(s_p), s_r_t, jnp.zeros((), work))
        t_m_t = jnp.where(jnp.isfinite(t_p), t_m_t, jnp.zeros((), t_work))
        t_p_safe = jnp.where(tile_fin, t_p, jnp.zeros((), t_work))
        t_m_safe = jnp.where(tile_fin, t_m_t, jnp.asarray(v_width, t_work))
        t_t_safe = jnp.where(tile_fin, t_t, jnp.zeros((), t_work))
        ns_pk = jnp.maximum(s_pk, s_p)
        ns_ms = rescaled(s_pk, s_ms, ns_pk) + rescaled(s_p, s_m_t, ns_pk)
        ns_rs = rescaled(s_pk, s_rs, ns_pk) + rescaled(s_p, s_r_t, ns_pk)
        nt_pk = jnp.maximum(t_pk, t_p_safe)
        nt_ms = rescaled(t_pk, t_ms, nt_pk) + rescaled(t_p_safe, t_m_safe, nt_pk)
        kl_next = _distill_merge_kl(st_pk, st_ms, tt_pk, tt_ms, kl_sum, s_sum, own, t_safe, s_p, s_m_t,
                                    t_p_safe, t_m_safe, tau, kl_work, valid_col, unit_temp=unit_temp)
        extra_out, extra_slot = list(extra), 0
        if predict:
            assert s_top is not None
            better = s_top[0] > extra_out[0]
            extra_out[0] = jnp.where(better, s_top[0], extra_out[0])
            extra_out[1] = jnp.where(better, s_top[1], extra_out[1])
            extra_slot = 2
        if use_top20:
            tile_top, _ = jax.lax.top_k(own, min(k_top, v_width))
            extra_out[extra_slot] = jax.lax.top_k(
                jnp.concatenate([extra_out[extra_slot], tile_top], axis=-1), k_top)[0]
        elif use_full_ent:
            s_p_ref = jnp.where(jnp.isfinite(s_p), s_p, jnp.zeros((), work))
            s_diff = jnp.where(jnp.isneginf(own), jnp.zeros((), work), own - s_p_ref[:, None])
            ent_t = jnp.sum(jnp.exp(own - s_p_ref[:, None]) * s_diff, axis=-1)
            e_d1 = jnp.where((s_ms > 0) & jnp.isfinite(s_pk), s_pk - ns_pk, jnp.zeros((), work))
            e_d2 = jnp.where((s_m_t > 0) & jnp.isfinite(s_p), s_p - ns_pk, jnp.zeros((), work))
            extra_out[extra_slot] = (
                jnp.where(s_ms > 0, rescaled(s_pk, extra_out[extra_slot] + e_d1 * s_ms, ns_pk), 0.0)
                + jnp.where(s_m_t > 0, rescaled(s_p, ent_t + e_d2 * s_m_t, ns_pk), 0.0))
        return (s_tgt + s_t, ns_pk, ns_ms, ns_rs, t_tgt + t_t_safe, nt_pk, nt_ms, t_fin & tile_fin,
                *kl_next, tuple(extra_out))

    extra_init: list[jax.Array] = []
    if predict:
        extra_init.extend([jnp.full((n,), -jnp.inf, work), jnp.zeros((n,), jnp.int32)])
    if use_top20:
        extra_init.append(jnp.full((n, k_top), -jnp.inf, work))
    elif use_full_ent:
        extra_init.append(jnp.zeros((n,), work))
    init_v = (jnp.zeros((n,), work), jnp.full((n,), -jnp.inf, work),
              jnp.zeros((n,), work), jnp.zeros((n,), work),
              jnp.zeros((n,), t_work), jnp.full((n,), -jnp.inf, t_work),
              jnp.zeros((n,), t_work), jnp.ones((n,), bool),
              jnp.full((n,), -jnp.inf, kl_work), jnp.zeros((n,), kl_work),
              jnp.full((n,), -jnp.inf, kl_work), jnp.zeros((n,), kl_work),
              jnp.zeros((n,), kl_work), jnp.zeros((n,), kl_work), tuple(extra_init))
    (s_tgt, s_pk, s_ms, s_rs, t_tgt, t_pk, t_ms, t_fin,
     st_pk, st_ms, tt_pk, tt_ms, kl_sum, s_sum, extra) = _over_tiles(init_v, vocab, vocab_tile, vocab_step)
    log_z, losses = s_pk + jnp.log(s_ms), target_loss(s_pk, s_ms, s_tgt)
    taught_raw = target_loss(t_pk, t_ms, t_tgt)
    finite = kept_h & t_fin & jnp.isfinite(taught_raw)
    taught = jnp.where(finite, taught_raw, jnp.zeros((), t_work))
    kept_vocab = (jnp.asarray(vocab, kl_work) if excluded is None else
                  jnp.where((excluded >= 0) & (excluded < vocab), vocab - 1, vocab).astype(kl_work))
    kl_fin = jnp.log(st_ms) - jnp.log(tt_ms) + kl_sum / tt_ms
    kl_unif = -jnp.log(kept_vocab) + (st_pk + jnp.log(st_ms)) - s_sum / kept_vocab
    divergence = jnp.where(finite, kl_fin, kl_unif)
    top = extra[1].astype(labels.dtype) if predict else jnp.zeros_like(labels)
    outs = ((losses, top, log_z, taught, divergence, finite) if gate == "none"
            else (losses, top, log_z, taught, divergence,
                  _distill_gate(gate, losses, s_ms, extra, 2 if predict else 0, k_top, work), finite))
    norms = ((s_pk, s_ms, s_rs, tt_pk, tt_ms, finite) if unit_temp
             else (s_pk, s_ms, s_rs, st_pk, st_ms, tt_pk, tt_ms, finite))
    return outs, norms


def _distill_fwd(tile: tuple[int, int], products: tuple, ref_cap, predict: bool, gate: TokenGate,
                 unit_temp: bool, table_axes: tuple[tuple[str, ...], tuple[str, ...]],
                 ref_axes: tuple[tuple[str, ...], tuple[str, ...]], hidden, table, targets, weights, kept,
                 temperatures, reference, excluded, cap, columns, ref_table, ref_columns):
    """Vocab-tiled distillation forward: streams both heads tile-by-tile, tracks online softmax/KL/top-20
    summaries, and saves only compact per-token normalizers for `_distill_bwd`."""
    from .chunked import _gather_axes, _operand_dtype, _over_tiles

    work, t_work = at_least_fp32(hidden.dtype), at_least_fp32(reference.dtype)
    kl_work = jnp.promote_types(work, temperatures.dtype)
    s_op, t_op = _operand_dtype(products[0], work), _operand_dtype(products[1], t_work)
    s_gather = s_op if narrower(jnp.dtype(s_op), table.dtype) else table.dtype
    t_gather = t_op if narrower(jnp.dtype(t_op), ref_table.dtype) else ref_table.dtype
    s_table = _gather_axes(table.astype(s_gather), table_axes).astype(s_op)
    t_table = _gather_axes(ref_table.astype(t_gather), ref_axes).astype(t_op)
    rows, positions = targets.shape
    vocab, features, t_features = s_table.shape[0], s_table.shape[1], reference.shape[-1]
    per = max(1, min(positions, tile[0] // rows))
    vocab_tile = max(1, min(vocab, tile[1]))
    n_outs = 6 if gate == "none" else 7
    out_init = (jnp.zeros((rows, positions), work), jnp.zeros_like(targets),
                jnp.zeros((rows, positions), work), jnp.zeros((rows, positions), t_work),
                jnp.zeros((rows, positions), kl_work),
                *((jnp.zeros((rows, positions), work),) if gate != "none" else ()),
                jnp.zeros((rows, positions), bool))
    norm_init = ((jnp.zeros((rows, positions), work), jnp.ones((rows, positions), work),
                  jnp.zeros((rows, positions), work), jnp.zeros((rows, positions), kl_work),
                  jnp.ones((rows, positions), kl_work), jnp.zeros((rows, positions), bool))
                 if unit_temp else
                 (jnp.zeros((rows, positions), work), jnp.ones((rows, positions), work),
                  jnp.zeros((rows, positions), work), jnp.zeros((rows, positions), kl_work),
                  jnp.ones((rows, positions), kl_work), jnp.zeros((rows, positions), kl_work),
                  jnp.ones((rows, positions), kl_work), jnp.zeros((rows, positions), bool)))

    def pos_step(p_start, carry, p_size):
        weighed = jnp.any(jax.lax.dynamic_slice_in_dim(weights, p_start, p_size, axis=1) != 0)

        def active(_):
            n = rows * p_size
            s_h = jax.lax.dynamic_slice_in_dim(hidden, p_start, p_size, axis=1).reshape(
                n, features).astype(s_op)
            t_h = jax.lax.dynamic_slice_in_dim(reference, p_start, p_size, axis=1).reshape(
                n, t_features).astype(t_op)
            labels = jax.lax.dynamic_slice_in_dim(targets, p_start, p_size, axis=1).reshape(n)
            kept_h = jax.lax.dynamic_slice_in_dim(kept, p_start, p_size, axis=1).reshape(n)
            tau = jax.lax.dynamic_slice_in_dim(temperatures, p_start, p_size, axis=1).reshape(n)
            outs, norms = _distill_slice_fwd(
                s_h, t_h, labels, kept_h, tau, s_table, t_table, excluded, cap, columns, ref_cap,
                ref_columns, products, vocab_tile, work, t_work, kl_work,
                predict=predict, gate=gate, unit_temp=unit_temp)
            return tuple(v.reshape(rows, p_size) for v in (*outs, *norms))

        def skipped(_):
            z_w, o_w = jnp.zeros((rows, p_size), work), jnp.ones((rows, p_size), work)
            z_k, o_k = jnp.zeros((rows, p_size), kl_work), jnp.ones((rows, p_size), kl_work)
            k_h = jax.lax.dynamic_slice_in_dim(kept, p_start, p_size, axis=1)
            s_outs = (z_w, jnp.zeros((rows, p_size), targets.dtype), z_w,
                      jnp.zeros((rows, p_size), t_work), z_k,
                      *((z_w,) if gate != "none" else ()), k_h)
            s_norms = ((z_w, o_w, z_w, z_k, o_k, k_h) if unit_temp
                       else (z_w, o_w, z_w, z_k, o_k, z_k, o_k, k_h))
            return (*s_outs, *s_norms)

        part = jax.lax.cond(weighed, active, skipped, None)
        return tuple(jax.lax.dynamic_update_slice_in_dim(acc, val, p_start, axis=1)
                     for acc, val in zip(carry, part, strict=True))

    done = _over_tiles((*out_init, *norm_init), positions, per, pos_step)
    return done[:n_outs], done[n_outs:]


def _distill_kl_cotangent(own, t_h, t_mat, t_cols_tile, t_prec, ref_cap, v_first, excluded, vocab: int,
                          sp, sm, stp, stm, tp, tm, fin, dd, tau, t_work, kl_work, *, unit_temp: bool):
    """Per-tile forward KL cotangent `(d_div / tau) * (p_s - q_t)` in `kl_work`."""
    from .chunked import _whole_logits, _widened, _without

    raw_t = _whole_logits(t_h, t_mat, t_prec)
    theirs = _without(capped_logits(t_cols_tile.logits(_widened(raw_t)), ref_cap), v_first, excluded)
    t_clean = jnp.where(jnp.isfinite(theirs), theirs, jnp.zeros((), t_work))
    t_safe = _without(t_clean, v_first, excluded)
    if unit_temp:
        p_s = jnp.exp(own.astype(kl_work) - sp.astype(kl_work)[:, None]) / sm.astype(kl_work)[:, None]
        q_fin = jnp.exp(t_safe.astype(kl_work) - tp[:, None]) / tm[:, None]
        scale_div = dd
    else:
        p_s = jnp.exp(own.astype(kl_work) / tau[:, None] - stp[:, None]) / stm[:, None]
        q_fin = jnp.exp(t_safe.astype(kl_work) / tau[:, None] - tp[:, None]) / tm[:, None]
        scale_div = dd / tau
    kept_vocab = (jnp.asarray(vocab, kl_work) if excluded is None else
                  jnp.where((excluded >= 0) & (excluded < vocab), vocab - 1, vocab).astype(kl_work))
    q_t = jnp.where(fin[:, None], q_fin, jnp.asarray(1.0, kl_work) / kept_vocab)
    return _without(scale_div[:, None] * (p_s - q_t), v_first, excluded, value=0.0)


def _distill_bwd_pos_step(p_start, carry, p_size, *, hidden, weights, targets, reference, temperatures,
                          s_peaks, s_masses, s_rests, st_peaks, st_masses, tt_peaks, tt_masses, finites,
                          d_loss, d_part, d_div, has_div: bool, s_mat, s_prod_mat, s_cols_tile, t_mat,
                          t_cols_tile, cap, ref_cap, v_first, excluded, vocab: int, rows: int, features: int,
                          t_features: int, s_prec, t_prec, s_op, t_op, work, t_work, kl_work,
                          unit_temp: bool):
    """Accumulate one position slice's student CE+KL and head-tile gradients inside `_distill_bwd`."""
    from .chunked import _capped, _head_backward, _softmax_cotangent, _whole_logits, _widened, _without

    weighed = jnp.any(jax.lax.dynamic_slice_in_dim(weights, p_start, p_size, axis=1) != 0)

    def active(inner):
        d_st, d_m, d_c, d_t = inner
        n = rows * p_size
        s_h_flat = jax.lax.dynamic_slice_in_dim(hidden, p_start, p_size, axis=1).reshape(n, features)
        s_h = rounded_operand(s_h_flat.astype(work), s_op)

        def sl(x):
            return jax.lax.dynamic_slice_in_dim(x, p_start, p_size, axis=1).reshape(n)

        raw_s = _whole_logits(s_h, s_mat, s_prec)
        own_raw, pullback = _capped(_widened(raw_s), cap, s_cols_tile, 1.0)
        own = _without(own_raw, v_first, excluded)
        sp, sm = sl(s_peaks), sl(s_masses)
        cot = _softmax_cotangent(own, v_first, excluded, sp, sm, sl(s_rests), sl(targets),
                                 sl(d_loss), sl(d_part))
        if has_div:
            assert t_mat is not None
            t_h = jax.lax.dynamic_slice_in_dim(reference, p_start, p_size, axis=1).reshape(
                n, t_features).astype(t_op)
            kl_cot = _distill_kl_cotangent(
                own, t_h, t_mat, t_cols_tile, t_prec, ref_cap, v_first, excluded, vocab,
                sp, sm, sl(st_peaks), sl(st_masses), sl(tt_peaks), sl(tt_masses),
                sl(finites), sl(d_div), sl(temperatures), t_work, kl_work, unit_temp=unit_temp)
            cot = cot + kl_cot.astype(work)
        st_tile, mat_tile, cap_tile, terms_tile = _head_backward(
            pullback, cot, s_prod_mat, s_h_flat.astype(s_op), s_prec, work)
        d_t = jax.tree.map(added_to, d_t, terms_tile)
        prior = tuple(jax.lax.dynamic_slice_in_dim(f, p_start, p_size, axis=1) for f in d_st)
        st_reshaped = st_tile.reshape(rows, p_size, features)
        d_st = tuple(jax.lax.dynamic_update_slice_in_dim(f, added, p_start, axis=1)
                     for f, added in zip(d_st, added_to(prior, st_reshaped), strict=True))
        if d_c is not None and cap_tile is not None:
            d_c = added_to(d_c, cap_tile)
        return d_st, (None if d_m is None else added_to(d_m, mat_tile)), d_c, d_t

    return jax.lax.cond(weighed, active, lambda inner: inner, carry)


def _distill_bwd(tile: tuple[int, int], products: tuple, ref_cap, predict: bool, gate: TokenGate,
                 unit_temp: bool, table_axes: tuple[tuple[str, ...], tuple[str, ...]],
                 ref_axes: tuple[tuple[str, ...], tuple[str, ...]], saved, operands, cotangents, live):
    """Vocab-tiled distillation backward: fuses student CE + logZ (`_softmax_cotangent` with global `rests`)
    and KL cotangents in fp32 before one bf16 rounding, gathering narrow head operands without a full fp32
    primal table copy while accumulating and reduce-scattering `d_table` in `table.dtype`."""
    from .chunked import (
        BF16,
        _gather_axes,
        _live,
        _operand_dtype,
        _over_tiles,
        _scatter_axes,
        _token_sum,
        running_sum,
        running_total,
    )

    del predict, gate
    (hidden, table, targets, weights, _kept, temperatures, reference, excluded, cap,
     columns, ref_table, ref_columns) = operands
    work, t_work = at_least_fp32(hidden.dtype), at_least_fp32(reference.dtype)
    kl_work = jnp.promote_types(work, temperatures.dtype)
    s_prec, t_prec = products
    s_op, t_op = _operand_dtype(s_prec, work), _operand_dtype(t_prec, t_work)
    s_gather = s_op if narrower(jnp.dtype(s_op), table.dtype) else table.dtype
    s_table = _gather_axes(table.astype(s_gather), table_axes)
    rows, positions = targets.shape
    vocab, features, t_features = s_table.shape[0], s_table.shape[1], reference.shape[-1]
    per, vocab_tile = max(1, min(positions, tile[0] // rows)), max(1, min(vocab, tile[1]))
    d_loss_c, _, d_part_c, _, d_div_c, *_ = cotangents
    has_div = d_div_c is not None
    table_live = 1 in live
    d_loss = jnp.zeros((rows, positions), work) if d_loss_c is None else d_loss_c
    d_part = jnp.zeros((rows, positions), work) if d_part_c is None else d_part_c
    d_div = jnp.zeros((rows, positions), kl_work) if not has_div else d_div_c
    if unit_temp:
        s_peaks, s_masses, s_rests, tt_peaks, tt_masses, finites = saved
        st_peaks, st_masses = s_peaks, s_masses
    else:
        s_peaks, s_masses, s_rests, st_peaks, st_masses, tt_peaks, tt_masses, finites = saved
    t_gather = t_op if narrower(jnp.dtype(t_op), ref_table.dtype) else ref_table.dtype
    t_table = _gather_axes(ref_table.astype(t_gather), ref_axes).astype(t_op) if has_div else None

    def vocabulary(v_first, gradients, v_width):
        d_states, d_table, d_cap, d_columns = gradients
        stored = jax.lax.dynamic_slice_in_dim(s_table, v_first, v_width, axis=0)
        s_mat = rounded_operand(stored.astype(work), s_op)
        s_prod_mat = stored.astype(jnp.bfloat16) if s_prec is BF16 else s_mat
        t_mat = None if t_table is None else jax.lax.dynamic_slice_in_dim(t_table, v_first, v_width, axis=0)
        pos_step = functools.partial(
            _distill_bwd_pos_step, hidden=hidden, weights=weights, targets=targets, reference=reference,
            temperatures=temperatures, s_peaks=s_peaks, s_masses=s_masses, s_rests=s_rests,
            st_peaks=st_peaks, st_masses=st_masses, tt_peaks=tt_peaks, tt_masses=tt_masses, finites=finites,
            d_loss=d_loss, d_part=d_part, d_div=d_div, has_div=has_div, s_mat=s_mat, s_prod_mat=s_prod_mat,
            s_cols_tile=columns.sliced(v_first, v_width), t_mat=t_mat,
            t_cols_tile=ref_columns.sliced(v_first, v_width), cap=cap, ref_cap=ref_cap, v_first=v_first,
            excluded=excluded, vocab=vocab, rows=rows, features=features, t_features=t_features,
            s_prec=s_prec, t_prec=t_prec, s_op=s_op, t_op=t_op, work=work, t_work=t_work, kl_work=kl_work,
            unit_temp=unit_temp)
        d_states, d_matrix, d_cap, d_tile = _over_tiles(
            (d_states, tuple(_token_sum((v_width, features), work, positions, per)) if table_live else None,
             d_cap, jax.tree.map(lambda terms: _token_sum((v_width,), work, positions, per), columns)),
            positions, per, pos_step)
        if d_table is not None and d_matrix is not None:
            d_table = jax.lax.dynamic_update_slice_in_dim(
                d_table, running_total(d_matrix).astype(table.dtype), v_first, axis=0)
        d_columns = jax.tree.map(
            lambda whole, part: jax.lax.dynamic_update_slice_in_dim(whole, running_total(part), v_first, 0),
            d_columns, d_tile)
        return d_states, d_table, d_cap, d_columns

    d_states, d_table, d_cap, d_columns = _over_tiles(
        (tuple(_token_sum(hidden.shape, work, vocab, vocab_tile)),
         jnp.zeros(s_table.shape, table.dtype) if table_live else None,
         None if cap is None else running_sum(jnp.shape(cap), work),
         jax.tree.map(lambda terms: jnp.zeros(terms.shape, work), columns)),
        vocab, vocab_tile, vocabulary)
    d_table_out = _scatter_axes(d_table, table_axes) if d_table is not None else zero_from_primal(table)
    d_columns = jax.tree.map(lambda g, t: g.astype(t.dtype), d_columns, columns)
    d_states = running_total(d_states)
    d_cap = None if d_cap is None else running_total(d_cap).astype(jnp.asarray(cap).dtype)
    if table_live:
        d_states, (d_table_out, d_cap, d_columns) = with_gradients_formed(
            d_states.astype(hidden.dtype), (d_table_out, d_cap, d_columns))
    else:
        d_states, (d_cap, d_columns) = with_gradients_formed(
            d_states.astype(hidden.dtype), (d_cap, d_columns))
    zeros_ref_cols = jax.tree.map(zero_from_primal, ref_columns)
    return _live((d_states, d_table_out, zero_from_primal(targets), zero_from_primal(weights),
                  zero_from_primal(_kept), zero_from_primal(temperatures), zero_from_primal(reference),
                  zero_from_primal(excluded), d_cap, d_columns, zero_from_primal(ref_table),
                  zeros_ref_cols), live)


def _tiled_distillation(hidden, table, targets, weights, kept, temperatures, reference, excluded, cap,
                        columns, ref_table, ref_columns, *, tile: tuple[int, int],
                        products: tuple, ref_cap, predict: bool, gate: TokenGate, unit_temp: bool,
                        table_axes: tuple[tuple[str, ...], tuple[str, ...]] = ((), ()),
                        ref_axes: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())):
    """Vocab-tiled distillation bound behind `derivatives.bind` (`_distill_fwd` / `_distill_bwd`)."""
    statics = (tile, products, ref_cap, predict, gate, unit_temp, table_axes, ref_axes)
    meaning = functools.partial(_distill_meaning, *statics)
    forward = functools.partial(_distill_fwd, *statics)
    pulled = functools.partial(_distill_bwd, *statics)

    def impl(*args):
        return forward(*args)[0]

    return bind(Statement("test_the_lm_heads_hold_every_order_of_their_gradient", meaning=meaning),
                Realization(impl, launch=True, primal=impl, forward=forward, pulled=pulled,
                            zero_cotangents=True))(
        hidden, table, targets, weights, kept, temperatures, reference, excluded, cap,
        columns, ref_table, ref_columns)
