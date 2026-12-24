"""Attention prefill, FlashDecoding, and QSA `rime.*` composites."""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp

from .common import _emit, _take_optional


def _apply_attention_mask(scores: jax.Array, mask: str, window_size: int,
                          q_pos: jax.Array, k_pos: jax.Array) -> jax.Array:
    if mask == "full":
        return scores
    if mask == "causal":
        allowed = k_pos <= q_pos
    elif mask == "sliding_window":
        allowed = (k_pos <= q_pos) & (k_pos > q_pos - window_size)
    else:
        raise ValueError(f"Unsupported attention mask: {mask!r}")
    return jnp.where(allowed, scores, jnp.float32(-jnp.inf))


# 4. Attention Prefill, QSA & FlashDecoding (6 composites)
# ---------------------------------------------------------------------------

def _attention_prefill_fwd_f32(q: jax.Array, k: jax.Array, v: jax.Array, *, scale: float,
                               mask: str, window_size: int,
                               softcap: float | None) -> tuple[jax.Array, jax.Array]:
    bh_q, sq, _ = q.shape
    bh_kv, skv, _ = k.shape
    gqa = bh_q // bh_kv
    k_rep = jnp.repeat(k, gqa, axis=0).astype(jnp.float32)
    v_rep = jnp.repeat(v, gqa, axis=0).astype(jnp.float32)
    scores = jnp.einsum("bqd,bkd->bqk", q.astype(jnp.float32), k_rep) * jnp.float32(scale)
    if softcap is not None and softcap > 0.0:
        cap = jnp.float32(softcap)
        scores = cap * jnp.tanh(scores / cap)
    q_pos = jnp.arange(sq, dtype=jnp.int32)[None, :, None]
    k_pos = jnp.arange(skv, dtype=jnp.int32)[None, None, :]
    scores = _apply_attention_mask(scores, mask, window_size, q_pos, k_pos)
    lse = jax.nn.logsumexp(scores, axis=-1)
    probs = jnp.exp(scores - lse[:, :, None])
    out = jnp.einsum("bqk,bkd->bqd", probs, v_rep)
    return out, lse


def _softcap_pair(softcap: float | None) -> tuple[bool, float | None]:
    if softcap is not None and softcap > 0.0:
        return True, float(softcap)
    return False, None


def _attention_decomp(*operands: jax.Array, direction: str, mask: str, scale: float,
                      window_size: int = 0, softcap: bool = False,
                      softcap_val: float | None = None, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    del uses_pdl
    cap = softcap_val if softcap else None
    q, k, v = operands[0], operands[1], operands[2]
    if direction in ("forward", "fwd"):
        out, lse = _attention_prefill_fwd_f32(
            q, k, v, scale=scale, mask=mask, window_size=window_size, softcap=cap,
        )
        return out, lse, jnp.zeros_like(lse)
    # Backward operands: (Q, K, V, dO, LSE, LSE_tail, D, dQ_init) -> (dQ, dK, dV) in f32.
    dout = operands[3].astype(jnp.float32)
    dq_init = operands[7].astype(jnp.float32)

    def fwd_o(qi: jax.Array, ki: jax.Array, vi: jax.Array) -> jax.Array:
        return _attention_prefill_fwd_f32(
            qi, ki, vi, scale=scale, mask=mask, window_size=window_size, softcap=cap,
        )[0]
    _, vjp_fn = jax.vjp(fwd_o, q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32))
    dq, dk, dv = vjp_fn(dout)
    return dq + dq_init, dk, dv


def attention(*operands: jax.Array, direction: str = "forward", mask: str = "causal",
              scale: float, window_size: int = 0, softcap: float | None = None,
              uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.attention` over rank-3 `[BH, S, D]` Q, K, V."""
    sc_on, sc_val = _softcap_pair(softcap)
    return _emit(
        "rime.attention", _attention_decomp, *operands,
        direction=direction, mask=mask, scale=float(scale),
        window_size=window_size if mask == "sliding_window" else None,
        softcap=sc_on, softcap_val=sc_val, uses_pdl=uses_pdl)


def _gather_paged_kv(k_pool: jax.Array, v_pool: jax.Array, page_table: jax.Array,
                     kv_head_major_pages: bool = False) -> tuple[jax.Array, jax.Array]:
    bsz, max_pages = page_table.shape
    if kv_head_major_pages:
        h_kv, num_pages, page_size, dk = k_pool.shape
        dv = v_pool.shape[3]
        safe = jnp.clip(page_table, 0, num_pages - 1)
        k = jnp.moveaxis(k_pool[:, safe].reshape(h_kv, bsz, max_pages * page_size, dk), 0, 2)
        v = jnp.moveaxis(v_pool[:, safe].reshape(h_kv, bsz, max_pages * page_size, dv), 0, 2)
        return k, v
    page_size, h_kv, dk = k_pool.shape[1], k_pool.shape[2], k_pool.shape[3]
    dv = v_pool.shape[3]
    safe = jnp.clip(page_table, 0, k_pool.shape[0] - 1)
    k = k_pool[safe].reshape(bsz, max_pages * page_size, h_kv, dk)
    v = v_pool[safe].reshape(bsz, max_pages * page_size, h_kv, dv)
    return k, v


def _attention_4d_f32(q: jax.Array, k: jax.Array, v: jax.Array, *, scale: float,
                      softcap: float | None, sinks: jax.Array | None,
                      mask_scores: Callable[[jax.Array], jax.Array]) -> tuple[jax.Array, jax.Array]:
    """Shared 4D `[B, S, H, D]` GQA attention core for decode and QSA."""
    bsz, sq, hq, _ = q.shape
    gqa = hq // k.shape[2]
    k_rep = jnp.repeat(k, gqa, axis=2).astype(jnp.float32)
    v_rep = jnp.repeat(v, gqa, axis=2).astype(jnp.float32)
    scores = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k_rep) * jnp.float32(scale)
    if softcap is not None and softcap > 0.0:
        cap = jnp.float32(softcap)
        scores = cap * jnp.tanh(scores / cap)
    scores = mask_scores(scores)
    if sinks is not None:
        sink_col = jnp.broadcast_to(sinks.astype(jnp.float32)[None, :, None, None], (bsz, hq, sq, 1))
        lse = jax.nn.logsumexp(jnp.concatenate([scores, sink_col], axis=-1), axis=-1)
    else:
        lse = jax.nn.logsumexp(scores, axis=-1)
    safe_lse = jnp.where(jnp.isfinite(lse), lse, jnp.float32(0.0))
    probs = jnp.where(jnp.isfinite(scores), jnp.exp(scores - safe_lse[:, :, :, None]), jnp.float32(0.0))
    out = jnp.einsum("bhqk,bkhd->bqhd", probs, v_rep)
    return out, lse


def _decode_attention_from_operands(operands: tuple[jax.Array, ...], *, scale: float, mask: str,
                                    page_size: int, has_sinks: bool, window_size: int,
                                    softcap: bool, softcap_val: float | None,
                                    kv_head_major_pages: bool) -> tuple[jax.Array, jax.Array]:
    q, k, v, kv_lens = operands[:4]
    (pt, sinks), _ = _take_optional(operands, 4, page_size > 0, has_sinks)
    if pt is not None:
        k, v = _gather_paged_kv(k, v, pt, kv_head_major_pages)
    sq, skv = q.shape[1], k.shape[1]

    def mask_decode(scores: jax.Array) -> jax.Array:
        k_pos = jnp.arange(skv, dtype=jnp.int32)[None, None, None, :]
        valid_k = k_pos < kv_lens[:, None, None, None]
        if mask == "causal" and sq > 1:
            q_pos = (kv_lens[:, None] - sq + jnp.arange(sq, dtype=jnp.int32)[None, :])[:, None, :, None]
            valid_k = valid_k & (k_pos <= q_pos)
        elif mask == "sliding_window":
            q_pos = (kv_lens[:, None] - sq + jnp.arange(sq, dtype=jnp.int32)[None, :])[:, None, :, None]
            valid_k = valid_k & (k_pos <= q_pos) & (k_pos > q_pos - window_size)
        return jnp.where(valid_k, scores, jnp.float32(-jnp.inf))

    return _attention_4d_f32(q, k, v, scale=scale, softcap=softcap_val if softcap else None,
                             sinks=sinks, mask_scores=mask_decode)


def _attention_decode_direct_decomp(
    *operands: jax.Array, scale: float, mask: str, page_size: int, has_sinks: bool,
    window_size: int = 0, softcap: bool = False, softcap_val: float | None = None,
    kv_head_major_pages: bool = False, accurate: bool = False, uses_pdl: bool = False,
) -> tuple[jax.Array, jax.Array]:
    del accurate, uses_pdl
    out_f, lse = _decode_attention_from_operands(
        operands, scale=scale, mask=mask, page_size=page_size, has_sinks=has_sinks,
        window_size=window_size, softcap=softcap, softcap_val=softcap_val,
        kv_head_major_pages=kv_head_major_pages)
    return out_f.astype(operands[0].dtype), lse


def attention_decode_direct(q: jax.Array, k: jax.Array, v: jax.Array, kv_lens: jax.Array,
                            *, page_table: jax.Array | None = None, sinks: jax.Array | None = None,
                            scale: float, mask: str = "full", page_size: int = 0,
                            kv_head_major_pages: bool = False, window_size: int = 0,
                            softcap: float | None = None, accurate: bool = False,
                            uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.attention_decode_direct` single-launch FlashDecode."""
    ops = [a for a in (q, k, v, kv_lens, page_table, sinks) if a is not None]
    sc_on, sc_val = _softcap_pair(softcap)
    return _emit(
        "rime.attention_decode_direct", _attention_decode_direct_decomp, *ops,
        scale=float(scale), mask=mask, page_size=page_size, has_sinks=sinks is not None,
        kv_head_major_pages=True if kv_head_major_pages else None,
        window_size=window_size if mask == "sliding_window" else None,
        softcap=sc_on, softcap_val=sc_val, accurate=accurate, uses_pdl=uses_pdl)


def _attention_decode_split_kv_decomp(*operands: jax.Array, scale: float, mask: str,
                                      page_size: int, has_sinks: bool, requested_splits: int,
                                      window_size: int = 0, softcap: bool = False,
                                      softcap_val: float | None = None,
                                      kv_head_major_pages: bool = False, accurate: bool = False,
                                      uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    del accurate, uses_pdl
    out_f, lse = _decode_attention_from_operands(
        operands, scale=scale, mask=mask, page_size=page_size, has_sinks=has_sinks,
        window_size=window_size, softcap=softcap, softcap_val=softcap_val,
        kv_head_major_pages=kv_head_major_pages)
    bsz, sq, hq, dv = out_f.shape
    splits = max(1, requested_splits)
    po = jnp.zeros((bsz * hq, sq, splits, dv), dtype=jnp.float32)
    plse = jnp.full((bsz * hq, sq, splits), jnp.float32(-jnp.inf), dtype=jnp.float32)
    po = po.at[:, :, 0, :].set(out_f.transpose(0, 2, 1, 3).reshape(bsz * hq, sq, dv))
    plse = plse.at[:, :, 0].set(lse.reshape(bsz * hq, sq))
    return po, plse


def attention_decode_split_kv(q: jax.Array, k: jax.Array, v: jax.Array, kv_lens: jax.Array,
                              *, page_table: jax.Array | None = None, sinks: jax.Array | None = None,
                              scale: float, requested_splits: int = 1, mask: str = "full",
                              page_size: int = 0, kv_head_major_pages: bool = False,
                              window_size: int = 0, softcap: float | None = None,
                              accurate: bool = False, uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.attention_decode_split_kv` returning `(partial_o, partial_lse)`."""
    ops = [a for a in (q, k, v, kv_lens, page_table, sinks) if a is not None]
    sc_on, sc_val = _softcap_pair(softcap)
    return _emit(
        "rime.attention_decode_split_kv", _attention_decode_split_kv_decomp, *ops,
        scale=float(scale), mask=mask, page_size=page_size, has_sinks=sinks is not None,
        kv_head_major_pages=True if kv_head_major_pages else None,
        requested_splits=requested_splits, window_size=window_size if mask == "sliding_window" else None,
        softcap=sc_on, softcap_val=sc_val, accurate=accurate, uses_pdl=uses_pdl)


def _attention_decode_merge_decomp(partial_o: jax.Array, partial_lse: jax.Array, *,
                                   accurate: bool, uses_pdl: bool,
                                   _out_dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
    del accurate, uses_pdl
    lse = jax.nn.logsumexp(partial_lse, axis=-1)
    safe = jnp.where(jnp.isfinite(lse), lse, jnp.float32(0.0))
    w = jnp.where(jnp.isfinite(partial_lse), jnp.exp(partial_lse - safe[:, :, None]), jnp.float32(0.0))
    out = jnp.sum(partial_o * w[:, :, :, None], axis=2)
    return out.astype(_out_dtype), lse


def attention_decode_merge(partial_o: jax.Array, partial_lse: jax.Array, *,
                           out_dtype: jnp.dtype, accurate: bool = False,
                           uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.attention_decode_merge` combining split-KV partials."""
    # `out_dtype` is inferred by `stage4_attention.rs` from `results[0].dtype` (not an attr).
    decomp = functools.partial(_attention_decode_merge_decomp, _out_dtype=jnp.dtype(out_dtype))
    return _emit("rime.attention_decode_merge", decomp, partial_o, partial_lse,
                 accurate=accurate, uses_pdl=uses_pdl)


def _qsa_fwd_f32(q: jax.Array, k: jax.Array, v: jax.Array, sinks: jax.Array | None,
                 q_doc_ids: jax.Array | None, k_doc_ids: jax.Array | None, *,
                 scale: float, mask: str, window_size: int,
                 softcap: float | None) -> tuple[jax.Array, jax.Array]:
    sq, skv = q.shape[1], k.shape[1]

    def mask_qsa(scores: jax.Array) -> jax.Array:
        q_pos = jnp.arange(sq, dtype=jnp.int32)[None, None, :, None]
        k_pos = jnp.arange(skv, dtype=jnp.int32)[None, None, None, :]
        scores = _apply_attention_mask(scores, mask, window_size, q_pos, k_pos)
        if q_doc_ids is not None and k_doc_ids is not None:
            same_doc = ((q_doc_ids[:, None, :, None] == k_doc_ids[:, None, None, :])
                        & (q_doc_ids[:, None, :, None] > 0))
            scores = jnp.where(same_doc, scores, jnp.float32(-jnp.inf))
        return scores

    return _attention_4d_f32(q, k, v, scale=scale, softcap=softcap, sinks=sinks, mask_scores=mask_qsa)


def _qsa_attention_fwd_decomp(*operands: jax.Array, scale: float, mask: str, has_sinks: bool,
                              has_doc_ids: bool, window_size: int = 0, softcap: bool = False,
                              softcap_val: float | None = None, accurate: bool = False,
                              uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    del accurate, uses_pdl
    q, k, v = operands[:3]
    (sinks, q_doc, k_doc), _ = _take_optional(operands, 3, has_sinks, has_doc_ids, has_doc_ids)
    out, lse = _qsa_fwd_f32(q, k, v, sinks, q_doc, k_doc, scale=scale, mask=mask,
                            window_size=window_size, softcap=softcap_val if softcap else None)
    return out.astype(q.dtype), lse


def qsa_attention_fwd(q: jax.Array, k: jax.Array, v: jax.Array, *, sinks: jax.Array | None = None,
                      q_doc_ids: jax.Array | None = None, k_doc_ids: jax.Array | None = None,
                      scale: float, mask: str = "causal", window_size: int = 0,
                      softcap: float | None = None, accurate: bool = False,
                      uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.qsa_attention_fwd` over `[B, S, H, D]` Q/K/V."""
    has_doc = q_doc_ids is not None
    if has_doc and k_doc_ids is None:
        k_doc_ids = q_doc_ids
    ops = [a for a in (q, k, v, sinks, q_doc_ids, k_doc_ids) if a is not None]
    sc_on, sc_val = _softcap_pair(softcap)
    return _emit(
        "rime.qsa_attention_fwd", _qsa_attention_fwd_decomp, *ops,
        scale=float(scale), mask=mask, has_sinks=sinks is not None, has_doc_ids=has_doc,
        window_size=window_size if mask == "sliding_window" else None,
        softcap=sc_on, softcap_val=sc_val, accurate=accurate, uses_pdl=uses_pdl)


def _qsa_attention_bwd_decomp(*operands: jax.Array, scale: float, mask: str, has_sinks: bool,
                              has_doc_ids: bool, window_size: int = 0, softcap: bool = False,
                              softcap_val: float | None = None, accurate: bool = False,
                              uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    q, k, v, _o, dout, _lse = operands[:6]
    (sinks, q_doc, k_doc), tail = _take_optional(operands, 6, has_sinks, has_doc_ids, has_doc_ids)
    dk_init = operands[tail].astype(jnp.float32)
    dv_init = operands[tail + 1].astype(jnp.float32)
    ds_init = operands[tail + 2].astype(jnp.float32) if has_sinks else None
    cap = softcap_val if softcap else None

    if sinks is not None and ds_init is not None:
        def fwd_with_sinks(qi: jax.Array, ki: jax.Array, vi: jax.Array, si: jax.Array) -> jax.Array:
            return _qsa_fwd_f32(
                qi, ki, vi, si, q_doc, k_doc, scale=scale, mask=mask,
                window_size=window_size, softcap=cap,
            )[0]
        _, vjp_fn = jax.vjp(fwd_with_sinks, q.astype(jnp.float32), k.astype(jnp.float32),
                            v.astype(jnp.float32), sinks.astype(jnp.float32))
        dq, dk, dv, ds = vjp_fn(dout.astype(jnp.float32))
        return dq.astype(q.dtype), dk + dk_init, dv + dv_init, ds + ds_init

    def fwd_plain(qi: jax.Array, ki: jax.Array, vi: jax.Array) -> jax.Array:
        return _qsa_fwd_f32(
            qi, ki, vi, None, q_doc, k_doc, scale=scale, mask=mask,
            window_size=window_size, softcap=cap,
        )[0]
    _, vjp_fn = jax.vjp(fwd_plain, q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32))
    dq, dk, dv = vjp_fn(dout.astype(jnp.float32))
    return dq.astype(q.dtype), dk + dk_init, dv + dv_init


def qsa_attention_bwd(q: jax.Array, k: jax.Array, v: jax.Array, out: jax.Array,
                      dout: jax.Array, lse: jax.Array, *, sinks: jax.Array | None = None,
                      q_doc_ids: jax.Array | None = None, k_doc_ids: jax.Array | None = None,
                      dk_init: jax.Array | None = None, dv_init: jax.Array | None = None,
                      dsinks_init: jax.Array | None = None, scale: float, mask: str = "causal",
                      window_size: int = 0, softcap: float | None = None, accurate: bool = False,
                      uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.qsa_attention_bwd` (aliased `dk`/`dv`/`dsinks` FP32 accumulators)."""
    has_doc = q_doc_ids is not None
    if has_doc and k_doc_ids is None:
        k_doc_ids = q_doc_ids
    dk0 = dk_init if dk_init is not None else jnp.zeros(k.shape, dtype=jnp.float32)
    dv0 = dv_init if dv_init is not None else jnp.zeros(v.shape, dtype=jnp.float32)
    ds0 = ((dsinks_init if dsinks_init is not None else jnp.zeros(sinks.shape, dtype=jnp.float32))
           if sinks is not None else None)
    ops = [a for a in (q, k, v, out, dout, lse, sinks, q_doc_ids, k_doc_ids, dk0, dv0, ds0) if a is not None]
    sc_on, sc_val = _softcap_pair(softcap)
    return _emit(
        "rime.qsa_attention_bwd", _qsa_attention_bwd_decomp, *ops,
        scale=float(scale), mask=mask, has_sinks=sinks is not None, has_doc_ids=has_doc,
        window_size=window_size if mask == "sliding_window" else None,
        softcap=sc_on, softcap_val=sc_val, accurate=accurate, uses_pdl=uses_pdl)
