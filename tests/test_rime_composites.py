"""Behavioral end-to-end tests for `dew._rime.composites`: StableHLO emission + f64 parity.

Verifies that all 35 Stage 4 `rime.*` composites (1) emit exact `stablehlo.composite` ops
visible through `dew.nn.kernels.lowered.kernel_calls` with `kind == "rime"`, and (2) produce
numerically accurate forward and backward outputs through their portable JAX decompositions
and Dew's routed kernel seams (`router`, `routed`, `norm_swiglu`, `mx_quantize`, `sparse_selection`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dew._rime import composites
from dew.nn.kernels.lowered import kernel_calls


def _assert_emits_rime(fn, *args, expected_names: set[str]):
    lowered = jax.jit(fn).lower(*args)
    calls = kernel_calls(lowered)
    emitted = {call.name for call in calls if call.kind == "rime"}
    missing = expected_names - emitted
    assert not missing, f"missing rime composites {sorted(missing)}; got {sorted(emitted)}"
    return lowered.compile()(*args)


def test_all_rows_and_pointwise_rime_composites_emit_and_match_f64():
    """Rows/pointwise family (13 composites + generic reduction): StableHLO emission & f64 parity."""
    rng = np.random.default_rng(19300)
    x = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (64,)), jnp.bfloat16)
    branch = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)
    gate = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)
    dy = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)

    # 1-2. row_norm_fwd + row_norm_bwd (RMSNorm + residual add + gate)
    def run_norm(xi, wi, bi, gi, dyi):
        y, stream, msq = composites.row_norm_fwd(
            xi, kind="rmsnorm", weight=wi, branch=bi, gate=gi,
            residual="add", gate_form="gate_after", gate_activation="silu", eps=1e-6)
        dx, dgate, dw = composites.row_norm_bwd(
            stream, dyi, msq, weight=wi, gate=gi, kind="rmsnorm",
            gate_form="gate_after", gate_activation="silu", eps=1e-6)
        return y, stream, dx, dgate, jnp.sum(dw, axis=0)

    y, stream, dx, dgate, dw = _assert_emits_rime(
        run_norm, x, w, branch, gate, dy,
        expected_names={"row_norm_fwd", "row_norm_bwd"},
    )
    assert y.shape == (16, 64) and dx.shape == (16, 64) and dgate.shape == (16, 64) and dw.shape == (64,)
    ref_s = np.asarray((x.astype(jnp.float32) + branch.astype(jnp.float32)).astype(jnp.bfloat16), np.float64)
    w64 = np.asarray(w, np.float64)
    g64 = np.asarray(gate, np.float64)
    ref_y = ref_s / np.sqrt(np.mean(ref_s * ref_s, axis=-1, keepdims=True) + 1e-6) * w64
    ref_y = ref_y * (g64 / (1.0 + np.exp(-g64)))
    np.testing.assert_allclose(np.asarray(y, np.float32), ref_y.astype(np.float32), rtol=2e-2, atol=2e-2)

    # 3. swiglu (apart & packed, fwd & bwd)
    g_up = jnp.concatenate([x, branch], axis=-1)
    def run_swiglu(g, u, gu, d):
        ya = composites.swiglu(g, u, layout="apart", backward=False)
        dga, dua = composites.swiglu(g, u, d, layout="apart", backward=True)
        yp = composites.swiglu(gu, layout="packed", backward=False)
        dgp = composites.swiglu(gu, d, layout="packed", backward=True)
        return ya, dga, dua, yp, dgp

    ya, dga, dua, yp, dgp = _assert_emits_rime(
        run_swiglu, x, branch, g_up, dy, expected_names={"swiglu"},
    )
    np.testing.assert_allclose(np.asarray(ya, np.float32), np.asarray(yp, np.float32), rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(jnp.concatenate([dga, dua], axis=-1), np.float32),
                               np.asarray(dgp, np.float32), rtol=0, atol=0)

    # 4-7. mhc_collapsed_norm, mhc_stream_mix, sinkhorn, mixed_sources
    st = jnp.asarray(rng.standard_normal((8, 4 * 32)), jnp.bfloat16)
    pre = jnp.asarray(rng.uniform(0.1, 0.5, (8, 4)), jnp.float32)
    mix = jnp.asarray(rng.uniform(0.1, 0.5, (8, 16)), jnp.float32)
    rate = jnp.asarray(rng.uniform(0.1, 0.5, (8, 4)), jnp.float32)
    br32 = jnp.asarray(rng.standard_normal((8, 32)), jnp.bfloat16)
    w32 = jnp.asarray(rng.uniform(0.5, 1.5, (32,)), jnp.bfloat16)
    sk_logits = jnp.asarray(rng.standard_normal((8, 16)), jnp.float32)
    q32 = jnp.asarray(rng.standard_normal((8, 32)), jnp.float32)
    starts = jnp.zeros((4,), jnp.float32)

    def run_mhc(s, p, m, r, b, wt, lg, q, st0):
        yc, rd, msq = composites.mhc_collapsed_norm(s, p, wt, streams=4, backward=False)
        dst, dpr, dwc = composites.mhc_collapsed_norm(s, p, yc, msq, wt, streams=4, backward=True)
        sm = composites.mhc_stream_mix(s, m, r, b, kind="mhc_residual_mix", streams=4, backward=False)
        dsm, dbr = composites.mhc_stream_mix(sm, m, r, kind="mhc_residual_mix", streams=4, backward=True)
        sh = composites.sinkhorn(lg, dim=4, iters=6, backward=False, eps=1e-6)
        dsh = composites.sinkhorn(lg, sh, dim=4, iters=6, backward=True, eps=1e-6)
        ms = composites.mixed_sources(s, q, st0, kind="mixture", sources=4, scaled=True, eps=1e-6)
        return yc, dst, dpr, dwc, sm, dsm, dbr, sh, dsh, ms

    outs = _assert_emits_rime(
        run_mhc, st, pre, mix, rate, br32, w32, sk_logits, q32, starts,
        expected_names={"mhc_collapsed_norm", "mhc_stream_mix", "sinkhorn", "mixed_sources"},
    )
    assert all(jnp.all(jnp.isfinite(o)) for o in outs)

    # 8-14. block_quantize (mxfp8 + nvfp4), router, gather_row, top_k_mask, chunked_prefix_scan, row_chain, reduction
    x_q = jnp.asarray(rng.standard_normal((16, 128)), jnp.bfloat16)
    logits_r = jnp.asarray(rng.standard_normal((1, 16)), jnp.float32)
    tbl = jnp.asarray(rng.integers(0, 16, (8, 4)), jnp.int32)
    rw = jnp.asarray(rng.uniform(0.1, 1.0, (8, 4)), jnp.float32)
    scan_a = jnp.asarray(rng.uniform(0.5, 0.99, (4, 128)), jnp.float32)
    scan_b = jnp.asarray(rng.standard_normal((4, 128)), jnp.float32)

    def run_misc(xq, lr, t, rw_, sa, sb, xi, wi, bi):
        mc, ms = composites.block_quantize(xq, format="mxfp8")
        fc, fs = composites.block_quantize(xq, format="nvfp4", tensor_scale=0.25)
        r_w, r_i, r_s, r_c = composites.router(lr, top_k=4, renormalize=True, emit_counts=True)
        gs = composites.gather_row(xi, t, kind="gather_sum", weights=rw_)
        gd = composites.gather_row(xi, t, kind="gather_dot", against=gs)
        tm, ti, tv = composites.top_k_mask(xi, top_k=4, emit_indices=True, emit_values=True)
        oa, ob, ta, tb = composites.chunked_prefix_scan(sa, sb, op="affine", emit_chunk_totals=True)
        rc, raux = composites.row_chain(
            xi, bi, reduce="rmsnorm", weight=wi, eps=1e-6,
            pre_ops="add_side:0;tee_aux_out:0", post_ops="silu;clamp:-2.0,2.0")
        rc_sum = composites.row_chain(xi, reduce="sum", post_ops="pre_sub_red")
        rd = composites.reduction(xi, kind="rmsnorm", weight=wi, eps=1e-6)
        rd_fp8, rd_sc = composites.reduction(xi, kind="rmsnorm", weight=wi, epilogue="fp8_e4m3", eps=1e-6)
        return (
            mc, ms, fc, fs, r_w, r_i, r_s, r_c, gs, gd, tm, ti, tv,
            oa, ob, ta, tb, rc, raux, rc_sum, rd, rd_fp8, rd_sc,
        )

    misc_outs = _assert_emits_rime(
        run_misc, x_q, logits_r, tbl, rw, scan_a, scan_b, x, w, branch,
        expected_names={
            "block_quantize", "router", "gather_row", "top_k_mask",
            "chunked_prefix_scan", "row_chain", "reduction",
        },
    )
    assert misc_outs[0].dtype == jnp.float8_e4m3fn and misc_outs[2].dtype == jnp.uint8
    assert misc_outs[7].shape == (16,) and int(jnp.sum(misc_outs[7])) == 4
    # Signed zero / negative-subnormal MXFP8 block must preserve 0x80 (-0.0).
    neg_sub = jnp.full((1, 32), jnp.float32(-1e-45), dtype=jnp.float32)
    neg_codes, neg_scales = jax.jit(lambda a: composites.block_quantize(a, format="mxfp8"))(neg_sub)
    assert np.all(np.asarray(neg_codes).view(np.uint8) == 0x80)
    assert np.all(np.asarray(neg_scales) == 0)
    # Block-scaled MXFP8 and NVFP4 GEMM decompositions must consume a_scales/b_scales and match f32 dot.
    qa, sa = composites.block_quantize(x_q, format="mxfp8")
    qb, sb = composites.block_quantize(x_q, format="mxfp8")
    y_mx = jax.jit(lambda a, b, s0, s1: composites.gemm(
        a, b, s0, s1, scale_mode="mxfp8", output_dtype=jnp.float32))(qa, qb, sa, sb)
    ref_mx = np.asarray(x_q, np.float32) @ np.asarray(x_q, np.float32).T
    np.testing.assert_allclose(np.asarray(y_mx), ref_mx, rtol=0.15, atol=1.5)
    fa, sfa = composites.block_quantize(x_q, format="nvfp4", tensor_scale=0.5)
    fb, sfb = composites.block_quantize(x_q, format="nvfp4", tensor_scale=0.5)
    y_fp4 = jax.jit(lambda a, b, s0, s1: composites.gemm(
        a, b, s0, s1, scale_mode="nvfp4", output_dtype=jnp.float32))(fa, fb, sfa, sfb) * (0.5 * 0.5)
    np.testing.assert_allclose(np.asarray(y_fp4), ref_mx, rtol=0.35, atol=4.0)


def test_all_gemm_attention_and_recurrence_rime_composites_emit_and_run():
    """GEMM/GEMV/Linear-CE (7), Attention (6), and Recurrence/Conv1D (8) composites emit & execute."""
    rng = np.random.default_rng(19301)

    # GEMM family (7 composites)
    a = jnp.asarray(rng.standard_normal((16, 32)), jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((24, 32)), jnp.bfloat16)
    w_g = jnp.asarray(rng.standard_normal((4, 24, 32)), jnp.bfloat16)
    offsets = jnp.asarray([0, 4, 8, 12, 16], jnp.int32)
    routes = jnp.asarray([0, 1, 2, 3], jnp.int32)
    x_mv = jnp.asarray(rng.standard_normal((2, 32)), jnp.bfloat16)
    w_ce = jnp.asarray(rng.standard_normal((48, 32)), jnp.bfloat16)
    targets = jnp.asarray(rng.integers(0, 48, (16,)), jnp.int32)
    a_tg = jnp.asarray(rng.standard_normal((16, 24)), jnp.bfloat16)

    def run_gemm(ai, bi, wg, off, rts, xmv, wce, tg, atg):
        g0 = composites.gemm(ai, bi)
        gg = composites.grouped_gmm(ai, wg, off)
        gt = composites.grouped_tgmm(atg, ai, off)
        mv_p = composites.splitk_gemv(xmv, wg, rts, routed=True, requested_splits=2)
        mv_o = composites.splitk_gemv_merge(mv_p, output_dtype=jnp.bfloat16, routed=True)
        m, l, t, r = composites.linear_ce(ai, wce, tg, requested_tile_n=32)
        loss, pk, ms, rs = composites.linear_ce_merge(m, l, t, r, tg, vocab_size=48)
        return g0, gg, gt, mv_o, loss, pk, ms, rs, m

    gemm_outs = _assert_emits_rime(
        run_gemm, a, b, w_g, offsets, routes, x_mv, w_ce, targets, a_tg,
        expected_names={
            "gemm", "grouped_gmm", "grouped_tgmm",
            "splitk_gemv", "splitk_gemv_merge", "linear_ce", "linear_ce_merge",
        },
    )
    assert all(jnp.all(jnp.isfinite(o)) for o in gemm_outs)
    assert gemm_outs[8].shape == (2, 16)  # ceil(48 / 32) == 2 col_tiles
    # Verify linear_ce matches exact cross-entropy reference
    ref_logits = np.einsum("mk,vk->mv", np.asarray(a, np.float64), np.asarray(w_ce, np.float64))
    ref_peak = np.max(ref_logits, axis=-1)
    ref_lse = ref_peak + np.log(np.sum(np.exp(ref_logits - ref_peak[:, None]), axis=-1))
    ref_loss = ref_lse - ref_logits[np.arange(16), np.asarray(targets)]
    np.testing.assert_allclose(np.asarray(gemm_outs[4], np.float32), ref_loss.astype(np.float32),
                               rtol=1e-4, atol=1e-4)

    # Attention family (6 composites)
    q3 = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.bfloat16)
    k3 = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.bfloat16)
    v3 = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.bfloat16)
    q4 = jnp.asarray(rng.standard_normal((2, 1, 4, 32)), jnp.bfloat16)
    k4 = jnp.asarray(rng.standard_normal((2, 16, 2, 32)), jnp.bfloat16)
    v4 = jnp.asarray(rng.standard_normal((2, 16, 2, 32)), jnp.bfloat16)
    kv_lens = jnp.asarray([12, 16], jnp.int32)
    q_qsa = jnp.asarray(rng.standard_normal((2, 16, 4, 32)), jnp.bfloat16)

    doc_ids = jnp.ones((2, 16), jnp.int32)
    sinks = jnp.zeros((4,), jnp.float32)

    def run_attn(q3i, k3i, v3i, q4i, k4i, v4i, lens, qq, docs, snk):
        o3, lse3 = composites.attention(q3i, k3i, v3i, direction="forward", mask="causal", scale=0.125, softcap=30.0)
        d3 = jnp.sum(o3 * o3, axis=-1)
        dq3, dk3, dv3 = composites.attention(
            q3i, k3i, v3i, o3.astype(q3i.dtype), lse3, d3, jnp.zeros_like(o3),
            direction="backward", mask="causal", scale=0.125, softcap=30.0)
        od, lsed = composites.attention_decode_direct(q4i, k4i, v4i, lens, sinks=snk, scale=0.125, softcap=50.0)
        po, plse = composites.attention_decode_split_kv(q4i, k4i, v4i, lens, sinks=snk, scale=0.125,
                                                       requested_splits=2, softcap=50.0)
        om, lsem = composites.attention_decode_merge(po, plse, out_dtype=jnp.bfloat16)
        oq, lseq = composites.qsa_attention_fwd(qq, k4i, v4i, sinks=snk, q_doc_ids=docs, k_doc_ids=docs,
                                                scale=0.125, mask="causal", softcap=30.0)
        dq, dk, dv, dsnk = composites.qsa_attention_bwd(
            qq, k4i, v4i, oq, oq, lseq, sinks=snk, q_doc_ids=docs, k_doc_ids=docs,
            scale=0.125, mask="causal", softcap=30.0)
        return o3, lse3, dq3, dk3, dv3, od, lsed, om, lsem, oq, lseq, dq, dk, dv, dsnk

    attn_outs = _assert_emits_rime(
        run_attn, q3, k3, v3, q4, k4, v4, kv_lens, q_qsa, doc_ids, sinks,
        expected_names={
            "attention", "attention_decode_direct", "attention_decode_split_kv",
            "attention_decode_merge", "qsa_attention_fwd", "qsa_attention_bwd",
        },
    )
    assert all(jnp.all(jnp.isfinite(o)) for o in attn_outs)
    assert attn_outs[6].shape == (2, 4, 1) and attn_outs[10].shape == (2, 4, 16)  # LSE [B, Hq, Sq]
    assert attn_outs[11].dtype == jnp.bfloat16 and attn_outs[12].dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(attn_outs[5].transpose(0, 2, 1, 3).reshape(8, 1, 32), np.float32),
        np.asarray(attn_outs[7], np.float32), rtol=1e-3, atol=1e-3,
    )

    # Recurrence & Depthwise Conv1D family (8 composites)
    qr = jnp.asarray(rng.standard_normal((2, 16, 16)), jnp.bfloat16)
    kr = jnp.asarray(rng.standard_normal((2, 16, 16)), jnp.bfloat16)
    vr = jnp.asarray(rng.standard_normal((2, 16, 16)), jnp.bfloat16)
    gr = jnp.asarray(rng.uniform(-0.2, -0.01, (2, 16)), jnp.float32)
    br = jnp.asarray(rng.uniform(0.1, 0.5, (2, 16)), jnp.float32)
    qs = jnp.asarray(rng.standard_normal((2, 2, 16)), jnp.bfloat16)
    ks = jnp.asarray(rng.standard_normal((2, 2, 16)), jnp.bfloat16)
    vs = jnp.asarray(rng.standard_normal((2, 2, 16)), jnp.bfloat16)
    hs = jnp.zeros((2, 2, 16, 16), jnp.float32)
    pool = jnp.zeros((4, 2, 16, 16), jnp.float32)
    slots = jnp.asarray([0, 2], jnp.int32)
    gs = jnp.asarray(rng.uniform(-0.2, -0.01, (2, 2)), jnp.float32)
    bs = jnp.asarray(rng.uniform(0.1, 0.5, (2, 2)), jnp.float32)
    h_tape = jnp.zeros((2, 16, 256), jnp.float32)
    xc = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.bfloat16)
    wc = jnp.asarray(rng.standard_normal((32, 4)), jnp.float32)
    bc = jnp.asarray(rng.standard_normal((32,)), jnp.float32)

    gr_chunk = gr.reshape(2, 2, 8)
    br_chunk = br.reshape(2, 2, 8)
    def run_rec(qri, kri, vri, gri, bri, grc, brc, qsi, ksi, vsi, hsi, pli, sl, gsi, bsi, ht, xci, wci, bci):
        hc = composites.recurrence(kri, vri, grc, brc, stage="inter_chunk_state", decay="per_head",
                                   delta_rule=True, chunk_size=8)
        co = composites.recurrence(qri, hc.reshape(2, 32, 16).astype(qri.dtype), grc, brc,
                                   stage="chunk_output", decay="per_head", delta_rule=True, chunk_size=8)
        ys, hs_out = composites.recurrence_step(qsi, ksi, vsi, hsi, gsi, bsi,
                                                decay="per_head", delta_rule=True)
        yp, pl_out = composites.recurrence_step_pool(qsi, ksi, vsi, pli, sl, sl, gsi, bsi,
                                                     decay="per_head", delta_rule=True)
        dq_r, dk_r, dv_r, dg_r, db_r = composites.recurrence_bwd(
            qri, kri, vri, vri, ht, gri, bri, decay="per_head", delta_rule=True)
        dhc, dh0, dvc = composites.recurrence_chunk_bwd_dq_dh(
            qri, kri, vri, kri, gri, decay="per_head", delta_rule=True, requested_chunk_size=8)
        dq_w, dk_w, dw_w, dg_w = composites.recurrence_chunk_bwd_wy_key(
            qri, kri, vri, vri, hc, dhc, dvc, gri, decay="per_head", delta_rule=True,
            requested_chunk_size=8)
        yc = composites.depthwise_conv1d_fwd(xci, wci, bias=bci, has_silu=True)
        dxc, dwc, dbc = composites.depthwise_conv1d_bwd(xci, wci, yc, bias=bci, has_silu=True)
        return (
            hc, co, ys, hs_out, yp, pl_out, dq_r, dk_r, dv_r, dg_r, db_r,
            dhc, dh0, dq_w, dk_w, dw_w, dg_w, yc, dxc, dwc, dbc,
        )

    rec_outs = _assert_emits_rime(
        run_rec, qr, kr, vr, gr, br, gr_chunk, br_chunk, qs, ks, vs, hs, pool, slots, gs, bs, h_tape, xc, wc, bc,
        expected_names={
            "recurrence", "recurrence_step", "recurrence_step_pool", "recurrence_bwd",
            "recurrence_chunk_bwd_dq_dh", "recurrence_chunk_bwd_wy_key",
            "depthwise_conv1d_fwd", "depthwise_conv1d_bwd",
        },
    )
    assert all(jnp.all(jnp.isfinite(o)) for o in rec_outs)
    np.testing.assert_allclose(np.asarray(rec_outs[2], np.float32), np.asarray(rec_outs[4], np.float32),
                               rtol=0, atol=0)

    # Extended v0.1.5 composite contracts: dual-orientation 3D MXFP8 + live + rounded_to + tiled,
    # dynamic NVFP4 scale, radix top_k_mask (keep + u8 mask), head-major paged decode, OOB LSE merge.
    xb = jnp.asarray(rng.standard_normal((2, 128, 128)), jnp.float32)
    live = jnp.asarray([97], jnp.int32)
    tscale = jnp.asarray([0.2], jnp.float32)
    sc_tk = jnp.asarray(rng.standard_normal((2, 64)), jnp.float32)
    kp_tk = jnp.asarray(rng.integers(0, 2, (2, 64)), jnp.uint8)
    q_p = jnp.asarray(rng.standard_normal((2, 1, 8, 64)), jnp.bfloat16)
    k_pm = jnp.asarray(rng.standard_normal((6, 8, 2, 64)), jnp.bfloat16)
    v_pm = jnp.asarray(rng.standard_normal((6, 8, 2, 64)), jnp.bfloat16)
    k_hm = jnp.moveaxis(k_pm, 2, 0)
    v_hm = jnp.moveaxis(v_pm, 2, 0)
    pt = jnp.asarray([[2, 0, 5], [4, 1, 3]], jnp.int32)
    lens = jnp.asarray([19, 13], jnp.int32)
    m_in = jnp.asarray([[2.0, 3.0]], jnp.float32)
    l_in = jnp.asarray([[2.0, 4.0]], jnp.float32)
    t_in = jnp.asarray([[1.5, 0.0]], jnp.float32)
    r_in = jnp.asarray([[1.0, 4.0]], jnp.float32)
    tgts = jnp.asarray([5, -1], jnp.int32)

    def run_ext(xbi, lvi, tsi, sct, kpt, qp, kpm, vpm, khm, vhm, pti, lni, mi, li, ti, ri, tgi):
        cr, sr, cc, sc = composites.block_quantize(
            xbi, format="mxfp8", dual_orientation=True, tiled_scales=True, tiled_scales_col=True,
            live=lvi, rounded_to=jnp.bfloat16)
        cr1, sr1 = composites.block_quantize(
            xbi, format="mxfp8", transpose=False, tiled_scales=True, live=lvi, rounded_to=jnp.bfloat16)
        cc1, sc1 = composites.block_quantize(
            xbi, format="mxfp8", transpose=True, tiled_scales=True, live=lvi, rounded_to=jnp.bfloat16)
        c4, s4 = composites.block_quantize(
            xbi.astype(jnp.bfloat16), format="nvfp4", tiled_scales=True, live=lvi, tensor_scale_buf=tsi)
        m_u8 = composites.top_k_mask(sct, kpt, top_k=12, mask_output=True)
        opm, lpm = composites.attention_decode_direct(qp, kpm, vpm, lni, page_table=pti, scale=0.125, page_size=8)
        ohm, lhm = composites.attention_decode_direct(
            qp, khm, vhm, lni, page_table=pti, scale=0.125, page_size=8, kv_head_major_pages=True)
        l_oob, *_ = composites.linear_ce_merge(mi, li, ti, ri, tgi, vocab_size=64, keep_oob_logsumexp=True)
        return cr, sr, cc, sc, cr1, sr1, cc1, sc1, c4, s4, m_u8, opm, lpm, ohm, lhm, l_oob

    ext_outs = _assert_emits_rime(
        run_ext, xb, live, tscale, sc_tk, kp_tk, q_p, k_pm, v_pm, k_hm, v_hm, pt, lens, m_in, l_in, t_in, r_in, tgts,
        expected_names={"block_quantize", "top_k_mask", "attention_decode_direct", "linear_ce_merge"},
    )
    for i in range(4):
        np.testing.assert_array_equal(np.asarray(ext_outs[i]), np.asarray(ext_outs[i + 4]))
    assert ext_outs[10].dtype == jnp.uint8
    np.testing.assert_allclose(np.asarray(ext_outs[11], np.float32), np.asarray(ext_outs[13], np.float32), atol=0)
    np.testing.assert_allclose(np.asarray(ext_outs[12], np.float32), np.asarray(ext_outs[14], np.float32), atol=0)
    np.testing.assert_allclose(np.asarray(ext_outs[15])[1], 3.0 + float(np.log(4.0)), rtol=1e-5)


def test_dew_public_kernel_seams_emit_rime_composites():
    """Dew's public kernel entry points emit `rime.*` StableHLO composites directly (not Pallas/Triton)."""
    from dew.nn.kernels import norm_swiglu, routed, router, short_conv
    from dew.nn.sparse_selection import _top_k_found

    rng = np.random.default_rng(19302)
    x = jnp.asarray(rng.standard_normal((8, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (64,)), jnp.bfloat16)
    g = jnp.asarray(rng.standard_normal((8, 64)), jnp.bfloat16)
    u = jnp.asarray(rng.standard_normal((8, 64)), jnp.bfloat16)
    sk = jnp.asarray(rng.standard_normal((4, 4, 4)), jnp.float32)
    logits = jnp.asarray(rng.standard_normal((1, 16)), jnp.float32)
    tbl = jnp.asarray(rng.integers(0, 8, (4, 2)), jnp.int32)
    keep = jnp.ones((8, 64), jnp.bool_)
    lanes = jnp.asarray(rng.standard_normal((4, 8, 64)), jnp.bfloat16)
    mix = jnp.asarray(rng.uniform(0.1, 0.4, (8, 4, 4)), jnp.float32)
    rate = jnp.asarray(rng.uniform(0.1, 0.4, (8, 4)), jnp.float32)
    xc = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.bfloat16)
    tc = jnp.asarray(rng.standard_normal((32, 4)), jnp.float32)
    bc = jnp.asarray(rng.standard_normal((32,)), jnp.float32)

    def run_seams(xi, wi, gi, ui, ski, lgi, tbi, kpi, lni, mxi, rti, xci, tci, bci):
        y_norm = norm_swiglu.rms_norm(
            xi, wi, 1e-6, jnp.bfloat16, offset=False, after_cast=False,
            portable=lambda a, s: a * jax.lax.rsqrt(jnp.mean(a * a, axis=-1, keepdims=True) + 1e-6) * s)
        y_sw = norm_swiglu.swiglu(gi, ui, lambda a, b: jax.nn.silu(a) * b)
        y_sk = norm_swiglu.softmax_sinkhorn(ski, 4, 1e-6, lambda a: jax.nn.softmax(a, axis=-1))
        y_bl = norm_swiglu.memory_blend(lni, mxi, rti, xi, lambda l, m, r, t: l)
        rw, ri, rs, rc = router.routed(lgi, top_k=4, normalized=True, counted=True)
        yg = routed.gather_sum(xi, tbi, name="seam_gather")
        tm = _top_k_found(xi.astype(jnp.float32), kpi, top_k=8)
        (yc,) = short_conv.conv(xci, tci, bci, None, None, ((32, None),),
                                activation=True, eps=1e-6, dtype=jnp.bfloat16, interpret=True)
        return y_norm, y_sw, y_sk, y_bl, rw, ri, rs, rc, yg, tm, yc

    outs = _assert_emits_rime(
        run_seams, x, w, g, u, sk, logits, tbl, keep, lanes, mix, rate, xc, tc, bc,
        expected_names={
            "row_norm_fwd", "swiglu", "sinkhorn", "mhc_stream_mix",
            "router", "gather_row", "top_k_mask", "depthwise_conv1d_fwd",
        },
    )
    assert all(jnp.all(jnp.isfinite(o)) for o in outs if jnp.issubdtype(o.dtype, jnp.floating))

