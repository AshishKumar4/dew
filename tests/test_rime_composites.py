"""Behavioral end-to-end tests for `dew._rime.composites`: StableHLO emission + f64 parity.

Verifies that all 35 Stage 4 `rime.*` composites (1) emit exact `stablehlo.composite` ops
visible through `dew.nn.kernels.lowered.kernel_calls` with `kind == "rime"`, and (2) produce
numerically accurate forward and backward outputs through their portable JAX decompositions
and Dew's routed kernel seams (`router`, `routed`, `norm_swiglu`, `sparse_selection`, `short_conv`).
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from reference_error import assert_rows_near

from dew._rime.composites import (
    attention as rime_attention,
    common as rime_common,
    gemm as rime_gemm,
    recurrence as rime_recurrence,
    rows as rime_rows,
)
from dew.nn.kernels import router
from dew.nn.kernels.lowered import kernel_calls


def _assert_emits_rime(fn, *args, expected_names: set[str]):
    """`fn` lowers each of Rime's `expected_names` composites, and so does its forward-mode derivative: a
    composite's value stays its launch under `jax.jvp`, its tangent its decomposition's (`common._emit`)."""
    tangents = tuple(np.ones(np.shape(each), np.float32).astype(np.asarray(each).dtype)
                     if jnp.issubdtype(np.asarray(each).dtype, jnp.floating)
                     else np.zeros(np.shape(each), jax.dtypes.float0) for each in args)
    lowered = jax.jit(fn).lower(*args)
    differentiated = jax.jit(lambda *each: jax.jvp(fn, each, tangents)).lower(*args)
    for program in (lowered, differentiated):
        emitted = {call.name for call in kernel_calls(program) if call.kind == "rime"}
        missing = expected_names - emitted
        assert not missing, f"missing rime composites {sorted(missing)}; got {sorted(emitted)}"
    return lowered.compile()(*args)


def _check_rows_norms_and_mhc(rng: np.random.Generator) -> None:
    x = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (64,)), jnp.bfloat16)
    branch = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)
    gate = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)
    dy = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)

    def run_norm(xi, wi, bi, gi, dyi):
        y, stream, msq = rime_rows.row_norm_fwd(
            xi, kind="rmsnorm", weight=wi, branch=bi, gate=gi,
            residual="add", gate_form="gate_after", gate_activation="silu", eps=1e-6)
        dx, dgate, dw = rime_rows.row_norm_bwd(
            stream, dyi, msq, weight=wi, gate=gi, kind="rmsnorm",
            gate_form="gate_after", gate_activation="silu", eps=1e-6)
        return y, stream, dx, dgate, jnp.sum(dw, axis=0)

    y, *_ = _assert_emits_rime(
        run_norm, x, w, branch, gate, dy, expected_names={"row_norm_fwd", "row_norm_bwd"})
    ref_s = np.asarray((x.astype(jnp.float32) + branch.astype(jnp.float32)).astype(jnp.bfloat16), np.float64)
    w64, g64 = np.asarray(w, np.float64), np.asarray(gate, np.float64)
    ref_y = ref_s / np.sqrt(np.mean(ref_s * ref_s, axis=-1, keepdims=True) + 1e-6) * w64
    ref_y = ref_y * (g64 / (1.0 + np.exp(-g64)))
    assert_rows_near(np.asarray(y, np.float32), ref_y.astype(np.float32), "row_norm_fwd", scaled=2e-2)

    g_up = jnp.concatenate([x, branch], axis=-1)

    def run_swiglu(g, u, gu, d):
        ya = rime_rows.swiglu(g, u, layout="apart", backward=False)
        dga, dua = rime_rows.swiglu(g, u, d, layout="apart", backward=True)
        yp = rime_rows.swiglu(gu, layout="packed", backward=False)
        dgp = rime_rows.swiglu(gu, d, layout="packed", backward=True)
        return ya, dga, dua, yp, dgp

    ya, dga, dua, yp, dgp = _assert_emits_rime(run_swiglu, x, branch, g_up, dy, expected_names={"swiglu"})
    np.testing.assert_array_equal(np.asarray(ya, np.float32), np.asarray(yp, np.float32))
    np.testing.assert_array_equal(
        np.asarray(jnp.concatenate([dga, dua], axis=-1), np.float32), np.asarray(dgp, np.float32))

    # A gate and up of two dtypes, either way round: their product in fp32, each gradient in its operand's
    # dtype, the up's coefficient SiLU rounded to the gate's dtype (identity for an fp32 gate).
    for gate, up in ((x.astype(jnp.float32), branch), (x, branch.astype(jnp.float32))):
        cotangent = dy.astype(jnp.float32)
        y, dg, du = _assert_emits_rime(
            lambda g, u, d: (rime_rows.swiglu(g, u, layout="apart", backward=False),
                             *rime_rows.swiglu(g, u, d, layout="apart", backward=True)),
            gate, up, cotangent, expected_names={"swiglu"})
        assert (y.dtype, dg.dtype, du.dtype) == (jnp.float32, gate.dtype, up.dtype)
        g64, u64, d64 = (np.asarray(each, np.float64) for each in (gate, up, cotangent))
        logistic = 1.0 / (1.0 + np.exp(-g64))
        coefficient = np.asarray(jnp.asarray(g64 * logistic, jnp.float32).astype(gate.dtype), np.float64)
        slope = logistic * (1.0 + g64 * (1.0 - logistic))
        for found, expected, label in ((y, coefficient * u64, "y"), (dg, d64 * u64 * slope, "dgate"),
                                       (du, d64 * coefficient, "dup")):
            assert_rows_near(np.asarray(found, np.float32), expected.astype(np.float32),
                             f"swiglu {gate.dtype}x{up.dtype} {label}", scaled=2e-2)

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
        yc, _rd, msq = rime_rows.mhc_collapsed_norm(s, p, wt, streams=4, backward=False)
        dst, dpr, dwc = rime_rows.mhc_collapsed_norm(s, p, yc, msq, wt, streams=4, backward=True)
        sm = rime_rows.mhc_stream_mix(s, m, r, b, kind="mhc_residual_mix", streams=4, backward=False)
        dsm, dbr = rime_rows.mhc_stream_mix(sm, m, r, kind="mhc_residual_mix", streams=4, backward=True)
        sh = rime_rows.sinkhorn(lg, dim=4, iters=6, backward=False, eps=1e-6)
        dsh = rime_rows.sinkhorn(lg, sh, dim=4, iters=6, backward=True, eps=1e-6)
        (ms,) = rime_rows.mixed_sources(s, jnp.eye(8, dtype=jnp.float32), q, st0, kind="mixture", sources=4,
                                        table_rows=8, scaled=True, eps=1e-6)
        return yc, dst, dpr, dwc, sm, dsm, dbr, sh, dsh, ms

    _assert_emits_rime(
        run_mhc, st, pre, mix, rate, br32, w32, sk_logits, q32, starts,
        expected_names={"mhc_collapsed_norm", "mhc_stream_mix", "sinkhorn", "mixed_sources"})


def _departed_f64(values, query, starts, *, sources: int, eps: float, bias=None, known=None, valid=None,
                  state=None) -> np.ndarray:
    """`rime.mixed_sources`' scaled read in float64, as Dew's depth read states it: each source's score its
    RMS-normed rows' product with the query over `sqrt(D)` plus its known score, an invalid source's none,
    its share their softmax (the valid sources' count times it, anchored), the read `sum (share (start +
    bias) - start) v`, plus a shifted read's state."""
    rows = values.shape[0]
    v = np.asarray(values, np.float64).reshape(rows, sources, -1)
    scores = np.einsum("rsd,rd->rs", v, np.asarray(query, np.float64)) / np.sqrt(
        np.mean(v * v, axis=-1) + eps) / math.sqrt(v.shape[-1])
    scores = scores + (0.0 if known is None else np.asarray(known, np.float64))
    if valid is not None:
        scores = np.where(np.asarray(valid) > 0, scores, -np.inf)
    shares = np.exp(scores - scores.max(axis=-1, keepdims=True))
    shares = shares / shares.sum(axis=-1, keepdims=True)
    start = np.asarray(starts, np.float64)[None, :, None]
    if bias is None:
        weighed = shares[..., None] - start
    else:
        count = sources if valid is None else int(np.sum(np.asarray(valid) > 0))
        weighed = count * shares[..., None] * (start + np.asarray(bias, np.float64)) - start
    departed = np.sum(weighed * v, axis=1)
    return departed if state is None else departed + np.asarray(state, np.float64)


@pytest.mark.parametrize("anchored", [False, True], ids=["mixture", "anchored"])
def test_a_mixed_sources_read_departs_from_its_starts_as_the_depth_read_states(anchored, monkeypatch):
    """`rime.mixed_sources` read as Dew's depth read states it, against float64 (`_departed_f64`): nonzero
    starts each source departs from, known scores added, an invalid source weighing none, and anchored, its
    bias and a shifted read's state; and two sources of equal scores starting at 1 and 0, whose read of
    values 1 and 3 is exactly 1."""
    from dew._rime import rows_dispatch

    rng = np.random.default_rng(19700)
    rows, sources, width = 8, 4, 32
    values = jnp.asarray(rng.standard_normal((rows, sources * width)), jnp.bfloat16)
    query = jnp.asarray(rng.standard_normal((rows, width)), jnp.float32)
    starts = jnp.asarray([1.0, 0.0, 0.5, -0.25], jnp.float32)
    known = jnp.asarray(rng.standard_normal((rows, sources)), jnp.float32)
    valid = jnp.asarray([1.0, 1.0, 0.0, 1.0], jnp.float32)
    extra = () if not anchored else (
        jnp.asarray(0.1 * rng.standard_normal((rows, sources, width)), jnp.float32),
        jnp.asarray(rng.standard_normal((rows, width)), jnp.bfloat16))

    def read(v, q, s, k, ok, *anchoring):
        # Each row its own table row: the identity's weights.
        bias, state = anchoring or (None, None)
        tables = () if bias is None else (bias.reshape(rows, -1),)
        shifting = () if state is None else (state,)
        operands = (v, jnp.eye(rows, dtype=jnp.float32), q, s, *tables, k, ok, *shifting)
        return rime_rows.mixed_sources(*operands, kind="mixture" if bias is None else "anchored",
                                       sources=sources, table_rows=rows, has_known=True, has_valid=True,
                                       shifted=state is not None, scaled=True)

    (found,) = _assert_emits_rime(read, values, query, starts, known, valid, *extra,
                                  expected_names={"mixed_sources"})
    if not anchored:
        # On a CUDA target outside `planned(...)`, a declined composite raises `CompositeDeclined`
        # instead of silently emitting a composite XLA would inline, while `declined(...)` still
        # reports the refusal cleanly without raising.
        def declined_call(x):
            return rime_rows.block_quantize(x, format="nvfp4", tensor_scale=1.0)

        with monkeypatch.context() as patched:
            patched.setattr(rows_dispatch, "target_sm", lambda: "sm_80")
            probe_x = jnp.zeros((16, 64), jnp.bfloat16)
            reason = rime_common.declined("sm_80", declined_call, probe_x)
            assert reason is not None and "rime.block_quantize" in reason, repr(reason)
            with pytest.raises(rime_common.CompositeDeclined) as declined_err:
                jax.jit(declined_call).lower(probe_x)
            assert declined_err.value.name == "rime.block_quantize"
            assert declined_err.value.target_sm == "sm_80"
            assert declined_err.value.reason
    assert found.dtype == (jnp.bfloat16 if anchored else jnp.float32)
    expected = _departed_f64(values, query, starts, sources=sources, eps=1e-6, known=known, valid=valid,
                             bias=extra[0] if anchored else None, state=extra[1] if anchored else None)
    form = "anchored" if anchored else "mixture"
    assert_rows_near(np.asarray(found, np.float32), expected.astype(np.float32), f"mixed_sources_{form}",
                     scaled=1e-2 if anchored else 1e-4)
    if not anchored:
        (two,) = _assert_emits_rime(
            lambda v, q, s: rime_rows.mixed_sources(v, jnp.eye(1, dtype=jnp.float32), q, s, kind="mixture",
                                                    sources=2, table_rows=1, scaled=False),
            jnp.asarray([[1.0, 3.0]], jnp.float32), jnp.zeros((1, 1), jnp.float32),
            jnp.asarray([1.0, 0.0], jnp.float32), expected_names={"mixed_sources"})
        assert_rows_near(np.asarray(two), np.ones((1, 1)), "mixed_sources_two", scaled=1e-6)


def _check_rows_and_quantization(rng: np.random.Generator) -> None:
    x = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)
    x_q = jnp.asarray(rng.standard_normal((16, 128)), jnp.bfloat16)
    logits_r = jnp.asarray(rng.standard_normal((1, 16)), jnp.float32)
    tbl = jnp.asarray(rng.integers(0, 16, (8, 4)), jnp.int32)
    rw = jnp.asarray(rng.uniform(0.1, 1.0, (8, 4)), jnp.float32)
    scan_a = jnp.asarray(rng.uniform(0.5, 0.99, (4, 128)), jnp.float32)
    scan_b = jnp.asarray(rng.standard_normal((4, 128)), jnp.float32)

    def run_misc(xq, lr, t, rw_, sa, sb, xi):
        mc, ms = rime_rows.block_quantize(xq, format="mxfp8")
        fc, fs = rime_rows.block_quantize(xq, format="nvfp4", tensor_scale=0.25)
        r_w, r_i, r_s, r_c = router.routed(lr, form=router.RouterForm(4), counted=True)
        gs = rime_rows.gather_row(xi, t, kind="gather_sum", weights=rw_)
        gd = rime_rows.gather_row(xi, t, kind="gather_dot", against=gs)
        tm = rime_rows.top_k_mask(xi, top_k=4)
        oa, ob = rime_rows.chunked_prefix_scan(sa, sb, op="affine")
        return mc, ms, fc, fs, r_w, r_i, r_s, r_c, gs, gd, tm, oa, ob

    misc_outs = _assert_emits_rime(
        run_misc, x_q, logits_r, tbl, rw, scan_a, scan_b, x,
        expected_names={"block_quantize", "router", "gather_row", "top_k_mask", "chunked_prefix_scan"})
    assert misc_outs[0].dtype == jnp.float8_e4m3fn and misc_outs[2].dtype == jnp.uint8
    # A routed sum of bf16 rows from an f32 initial into f32: its terms summed in f32 and rounded once.
    initial = jnp.asarray(rng.standard_normal((8, 64)), jnp.float32)
    (wide,) = _assert_emits_rime(
        lambda xi, t, w_, i0: (rime_rows.gather_row(xi, t, kind="gather_sum", weights=w_, initial=i0,
                                                    dtype=jnp.float32),),
        x, tbl, rw, initial, expected_names={"gather_row"})
    assert wide.dtype == jnp.float32
    summed = np.asarray(initial, np.float64) + np.einsum(
        "tk,tkd->td", np.asarray(rw, np.float64), np.asarray(x, np.float64)[np.asarray(tbl)])
    assert_rows_near(np.asarray(wide), summed.astype(np.float32), "gather_sum_bf16_to_f32", scaled=1e-5)
    assert misc_outs[7].shape == (16,) and int(jnp.sum(misc_outs[7])) == 4
    neg_sub = jnp.full((1, 32), jnp.float32(-1e-45), dtype=jnp.float32)
    neg_codes, neg_scales = jax.jit(lambda a: rime_rows.block_quantize(a, format="mxfp8"))(neg_sub)
    assert np.all(np.asarray(neg_codes).view(np.uint8) == 0x80)
    assert np.all(np.asarray(neg_scales) == 0)
    qa, sa = rime_rows.block_quantize(x_q, format="mxfp8")
    qb, sb = rime_rows.block_quantize(x_q, format="mxfp8")
    y_mx = jax.jit(lambda a, b, s0, s1: rime_gemm.gemm(
        a, b, s0, s1, scale_mode="block_scaled_mxfp8", output_dtype=jnp.float32))(qa, qb, sa, sb)
    ref_mx = np.asarray(x_q, np.float32) @ np.asarray(x_q, np.float32).T
    assert_rows_near(np.asarray(y_mx), ref_mx, "gemm_mxfp8", scaled=0.15)
    fa, sfa = rime_rows.block_quantize(x_q, format="nvfp4", tensor_scale=0.5)
    fb, sfb = rime_rows.block_quantize(x_q, format="nvfp4", tensor_scale=0.5)
    y_fp4 = jax.jit(lambda a, b, s0, s1: rime_gemm.gemm(
        a, b, s0, s1, scale_mode="block_scaled_nvfp4", output_dtype=jnp.float32))(fa, fb, sfa, sfb) * 0.25
    assert_rows_near(np.asarray(y_fp4), ref_mx, "gemm_nvfp4", scaled=0.35)


def test_all_rows_and_pointwise_rime_composites_emit_and_match_f64():
    """Rows/pointwise family (13 composites): each emitted as StableHLO, the forward
    values held to float64 where stated (the gated norm, quantization, GEMM; a SwiGLU of two dtypes, its
    gradients and their dtypes too). The backward's parity with a
    drawn cotangent is the public check-1 flows': tests/norm_swiglu_matrix.py's norms (the gated and the
    collapsed hyper-connection read among them) on one device and sharded, tests/sinkhorn_matrix.py, and the
    memory blend's Rime launch against XLA's mix (`test_rime_decode`'s blend contract)."""
    rng = np.random.default_rng(19300)
    _check_rows_norms_and_mhc(rng)
    _check_rows_and_quantization(rng)


def _check_gemm_and_attention_composites(rng: np.random.Generator) -> None:
    a = jnp.asarray(rng.standard_normal((16, 32)), jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((24, 32)), jnp.bfloat16)
    w_g = jnp.asarray(rng.standard_normal((4, 24, 32)), jnp.bfloat16)
    offsets = jnp.asarray([0, 4, 8, 12, 16], jnp.int32)
    x_mv = jnp.asarray(rng.standard_normal((2, 32)), jnp.bfloat16)
    w_ce = jnp.asarray(rng.standard_normal((48, 32)), jnp.bfloat16)
    targets = jnp.asarray(rng.integers(0, 48, (16,)), jnp.int32)
    a_tg = jnp.asarray(rng.standard_normal((16, 24)), jnp.bfloat16)

    def run_gemm(ai, bi, wg, off, xmv, wce, tg, atg):
        g0 = rime_gemm.gemm(ai, bi)
        gg = rime_gemm.grouped_gmm(ai, wg, off)
        gt = rime_gemm.grouped_tgmm(atg, ai, off)
        mv_o = rime_gemm.splitk_gemv(xmv, bi)
        m_t, l_t, t_t, r_t = rime_gemm.linear_ce(ai, wce, tg, requested_tile_n=32)
        loss, pk, ms, rs = rime_gemm.linear_ce_merge(m_t, l_t, t_t, r_t, tg, vocab_size=48)
        return g0, gg, gt, mv_o, loss, pk, ms, rs, m_t

    gemm_outs = _assert_emits_rime(
        run_gemm, a, b, w_g, offsets, x_mv, w_ce, targets, a_tg,
        expected_names={
            "gemm", "grouped_gmm", "grouped_tgmm",
            "splitk_gemv", "linear_ce", "linear_ce_merge",
        })
    assert all(jnp.all(jnp.isfinite(o)) for o in gemm_outs)
    assert gemm_outs[8].shape == (2, 16)
    ref_logits = np.einsum("mk,vk->mv", np.asarray(a, np.float64), np.asarray(w_ce, np.float64))
    ref_peak = np.max(ref_logits, axis=-1)
    ref_lse = ref_peak + np.log(np.sum(np.exp(ref_logits - ref_peak[:, None]), axis=-1))
    ref_loss = ref_lse - ref_logits[np.arange(16), np.asarray(targets)]
    assert_rows_near(
        np.asarray(gemm_outs[4], np.float32)[None, :], ref_loss.astype(np.float32)[None, :],
        "linear_ce", scaled=1e-4)

    q3 = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.bfloat16)
    k3 = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.bfloat16)
    v3 = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.bfloat16)
    q4 = jnp.asarray(rng.standard_normal((2, 1, 4, 32)), jnp.bfloat16)
    k4 = jnp.asarray(rng.standard_normal((2, 16, 2, 32)), jnp.bfloat16)
    v4 = jnp.asarray(rng.standard_normal((2, 16, 2, 32)), jnp.bfloat16)
    kv_lens = jnp.asarray([12, 16], jnp.int32)
    sinks = jnp.zeros((4,), jnp.float32)

    def run_attn(q3i, k3i, v3i, q4i, k4i, v4i, lens, snk):
        o3, lse3, t3 = rime_attention.attention_surface(q3i, k3i, v3i, layout="bhsd", mask="causal",
                                                        scale=0.125, softcap=30.0)
        given3 = {"layout": "bhsd", "mask": "causal", "scale": 0.125, "softcap": 30.0}
        rounded = o3.astype(q3i.dtype)
        (d3,) = rime_attention.attention_surface_delta(q3i, k3i, v3i, rounded, o3, lse3, t3, **given3)
        dq3, dk3, dv3 = rime_attention.attention_surface_backward(q3i, k3i, v3i, rounded, lse3, t3, d3,
                                                                  **given3)
        cache = rime_attention.DecodeCache(k4i, v4i)
        od, lsed = rime_attention.attention_decode_direct(q4i, cache, lens, sinks=snk, scale=0.125,
                                                          softcap=50.0)
        # The sinks are the merge's alone: a split takes the keys, its merge folds the sinks after them.
        po, plse = rime_attention.attention_decode_split_kv(q4i, cache, lens, scale=0.125, splits=2,
                                                            softcap=50.0)
        om, lsem = rime_attention.attention_decode_merge(po, plse, out_dtype=jnp.bfloat16, sinks=snk)
        return o3, lse3, dq3, dk3, dv3, od, lsed, om, lsem

    attn_outs = _assert_emits_rime(
        run_attn, q3, k3, v3, q4, k4, v4, kv_lens, sinks,
        expected_names={"attention", "attention_decode_direct", "attention_decode_split_kv",
                        "attention_decode_merge"})
    assert all(jnp.all(jnp.isfinite(o)) for o in attn_outs)
    assert attn_outs[6].shape == (2, 4, 1)
    assert_rows_near(
        np.asarray(attn_outs[5].transpose(0, 2, 1, 3).reshape(8, 32), np.float32),
        np.asarray(attn_outs[7].reshape(8, 32), np.float32), "decode_direct_vs_merge", scaled=1e-3)
    # Both log-sum-exps base-2 and the sinks in each: the split's merge is the direct call's.
    assert_rows_near(np.asarray(attn_outs[6], np.float32).reshape(1, 8),
                     np.asarray(attn_outs[8], np.float32).reshape(1, 8), "decode_direct_vs_merge_lse",
                     scaled=1e-3)


def _check_recurrence_and_extended_composites(rng: np.random.Generator) -> None:
    xc = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.bfloat16)
    wc = jnp.asarray(rng.standard_normal((32, 4)), jnp.float32)
    bc = jnp.asarray(rng.standard_normal((32,)), jnp.float32)

    def run_conv(xci, wci, bci):
        yc = rime_recurrence.depthwise_conv1d_fwd(xci, wci, bias=bci, has_silu=True)
        dxc, dwc, dbc = rime_recurrence.depthwise_conv1d_bwd(xci, wci, yc, bias=bci, has_silu=True)
        return yc, dxc, dwc, dbc

    conv_outs = _assert_emits_rime(run_conv, xc, wc, bc,
                                   expected_names={"depthwise_conv1d_fwd", "depthwise_conv1d_bwd"})
    assert all(jnp.all(jnp.isfinite(o)) for o in conv_outs)

    xb = jnp.asarray(rng.standard_normal((2, 128, 128)), jnp.float32)
    live, tscale = jnp.asarray([97], jnp.int32), jnp.asarray([0.2], jnp.float32)
    sc_tk = jnp.asarray(rng.standard_normal((2, 64)), jnp.float32)
    kp_tk = jnp.asarray(rng.integers(0, 2, (2, 64)), jnp.uint8)
    q_p = jnp.asarray(rng.standard_normal((2, 1, 8, 64)), jnp.bfloat16)
    k_pm = jnp.asarray(rng.standard_normal((6, 8, 2, 64)), jnp.bfloat16)
    v_pm = jnp.asarray(rng.standard_normal((6, 8, 2, 64)), jnp.bfloat16)
    pt, lens = jnp.asarray([[2, 0, 5], [4, 1, 3]], jnp.int32), jnp.asarray([19, 13], jnp.int32)
    m_in, l_in = jnp.asarray([[2.0, 3.0]], jnp.float32), jnp.asarray([[2.0, 4.0]], jnp.float32)
    t_in, r_in = jnp.asarray([[1.5, 0.0]], jnp.float32), jnp.asarray([[1.0, 4.0]], jnp.float32)
    tgts = jnp.asarray([5, -1], jnp.int32)

    def run_ext(xbi, lvi, tsi, sct, kpt, qp, kpm, vpm, khm, vhm, pti, lni, mi, li, ti, ri, tgi):
        cr, sr, cc, sc = rime_rows.block_quantize(
            xbi, format="mxfp8", dual_orientation=True, tiled_scales=True, tiled_scales_col=True,
            live=lvi, rounded_to=jnp.bfloat16)
        cr1, sr1 = rime_rows.block_quantize(
            xbi, format="mxfp8", transpose=False, tiled_scales=True, live=lvi, rounded_to=jnp.bfloat16)
        cc1, sc1 = rime_rows.block_quantize(
            xbi, format="mxfp8", transpose=True, tiled_scales=True, live=lvi, rounded_to=jnp.bfloat16)
        c4, s4 = rime_rows.block_quantize(
            xbi.astype(jnp.bfloat16), format="nvfp4", tiled_scales=True, live=lvi, tensor_scale_buf=tsi)
        m_u8 = rime_rows.top_k_mask(sct, kpt, top_k=12, mask_output=True)
        opm, lpm = rime_attention.attention_decode_direct(
            qp, rime_attention.DecodeCache(kpm, vpm, table=pti, head_major=False), lni, scale=0.125)
        ohm, lhm = rime_attention.attention_decode_direct(
            qp, rime_attention.DecodeCache(khm, vhm, table=pti), lni, scale=0.125)
        l_oob, *_ = rime_gemm.linear_ce_merge(mi, li, ti, ri, tgi, vocab_size=64, keep_oob_logsumexp=True)
        return cr, sr, cc, sc, cr1, sr1, cc1, sc1, c4, s4, m_u8, opm, lpm, ohm, lhm, l_oob

    ext_outs = _assert_emits_rime(
        run_ext, xb, live, tscale, sc_tk, kp_tk, q_p, k_pm, v_pm,
        jnp.moveaxis(k_pm, 2, 0), jnp.moveaxis(v_pm, 2, 0), pt, lens, m_in, l_in, t_in, r_in, tgts,
        expected_names={"block_quantize", "top_k_mask", "attention_decode_direct", "linear_ce_merge"})
    for i in range(4):
        np.testing.assert_array_equal(np.asarray(ext_outs[i]), np.asarray(ext_outs[i + 4]))
    assert ext_outs[10].dtype == jnp.uint8
    np.testing.assert_array_equal(np.asarray(ext_outs[11], np.float32), np.asarray(ext_outs[13], np.float32))
    np.testing.assert_array_equal(np.asarray(ext_outs[12], np.float32), np.asarray(ext_outs[14], np.float32))
    assert_rows_near(
        np.asarray(ext_outs[15])[1:2][None, :], np.asarray([[3.0 + float(np.log(4.0))]]),
        "linear_ce_merge_oob_lse", scaled=1e-5)

    # Edge-case witnesses: grouped_tgmm tail-row & all-zero exclusion, cancellation-safe
    # linear_ce_merge `(peak - target) + log(mass)`, and MXFP8 inf-block 0xFF scale.
    a_tail = jnp.concatenate([jnp.ones((6, 4), jnp.float32), jnp.full((4, 4), 100.0, jnp.float32)])
    b_tail = jnp.ones((10, 4), jnp.float32)
    dw_tail = rime_gemm.grouped_tgmm(a_tail, b_tail, jnp.asarray([0, 3, 3, 6], jnp.int32))
    assert_rows_near(np.asarray(dw_tail[0]), np.full((4, 4), 3.0), "grouped_tgmm_group0", scaled=1e-5)
    np.testing.assert_array_equal(np.asarray(dw_tail[1]), np.zeros((4, 4), np.float32))
    assert_rows_near(np.asarray(dw_tail[2]), np.full((4, 4), 3.0), "grouped_tgmm_group2", scaled=1e-5)
    dw_zero = rime_gemm.grouped_tgmm(a_tail, b_tail, jnp.asarray([0, 0, 0, 0], jnp.int32))
    np.testing.assert_array_equal(np.asarray(dw_zero), np.zeros((3, 4, 4), np.float32))
    loss_cancel, *_ = rime_gemm.linear_ce_merge(
        jnp.asarray([[16.0]], jnp.float32),
        jnp.asarray([[1.0 + float(np.exp(-16.0))]], jnp.float32),
        jnp.asarray([[16.0]], jnp.float32),
        jnp.asarray([[float(np.exp(-16.0))]], jnp.float32),
        jnp.asarray([0], jnp.int32),
        vocab_size=2,
    )
    assert_rows_near(
        np.asarray(loss_cancel)[None, :], np.asarray([[float(np.log1p(np.exp(-16.0)))]]),
        "linear_ce_merge_cancel", scaled=1e-3)
    _, inf_scales = rime_rows.block_quantize(jnp.full((1, 32), jnp.inf, jnp.float32), format="mxfp8")
    assert int(inf_scales[0, 0]) == 0xFF


def test_all_gemm_attention_and_recurrence_rime_composites_emit_and_run():
    """GEMM/GEMV/Linear-CE (7), Attention (6), and Conv1D (2) composites emit & execute."""
    rng = np.random.default_rng(19301)
    _check_gemm_and_attention_composites(rng)
    _check_recurrence_and_extended_composites(rng)


def _check_seam_numerical_parity(rng: np.random.Generator, x: jax.Array, g: jax.Array, w: jax.Array) -> None:
    from dew.nn import norms
    from dew.nn.kernels import generation

    # 1. BF16 injected RMSNorm rounds `branch * inject` to stream dtype before adding `x`.
    x_inj = jnp.full((1, 64), -1.0, jnp.bfloat16)
    br_inj = jnp.full((1, 64), 1.5, jnp.bfloat16)
    sc_inj = jnp.full((1,), 0.666, jnp.float32)
    y_inj, st_inj, _ = rime_rows.row_norm_fwd(
        x_inj, weight=jnp.ones((64,), jnp.bfloat16), branch=br_inj, inject=sc_inj,
        kind="rmsnorm", residual="injected", eps=1e-6)
    np.testing.assert_array_equal(np.asarray(st_inj), np.zeros((1, 64), np.float32))
    np.testing.assert_array_equal(np.asarray(y_inj), np.zeros((1, 64), np.float32))

    # 2. BF16 gated RMSNorm (`gate first, rounded` and `gate after, rounded`) matches Dew portable.
    for form in ("gate first, rounded", "gate after, rounded"):
        def gated_ref(xi, gi, wi, form=form):
            return norms.gated_rms_normalized(xi, gi, wi, 1e-6, jnp.bfloat16, "silu",
                                              implementation="xla", form=form)

        def gated_rime(xi, gi, wi, form=form):
            with generation.assumed("sm100"):
                return norms.gated_rms_normalized(xi, gi, wi, 1e-6, jnp.bfloat16, "silu",
                                                  implementation="rime", form=form)

        y_ref, pb_ref = jax.vjp(gated_ref, x, g, w)
        y_got, pb_got = jax.vjp(gated_rime, x, g, w)
        np.testing.assert_array_equal(np.asarray(y_got), np.asarray(y_ref))
        cot = jnp.asarray(rng.standard_normal(x.shape), jnp.bfloat16)
        for dg_got, dg_ref in zip(pb_got(cot), pb_ref(cot), strict=True):
            assert_rows_near(np.asarray(dg_got, np.float32), np.asarray(dg_ref, np.float32),
                             f"gated_bwd_{form}", scaled=5e-2)

    # 3. `gather_row(kind="gather_sum")` sums routes in 0..routes FP32 order, then adds `initial` post-sum.
    r_ord = jnp.asarray([[1.0, 1.0], [-1.0, -1.0], [float(np.float32(2.0 ** -25))] * 2], jnp.float32)
    i_ord = jnp.full((1, 2), np.float32(2.0 ** -25), jnp.float32)
    got_post = rime_rows.gather_row(r_ord[:2], jnp.asarray([[0, 1]], jnp.int32),
                                    kind="gather_sum", initial=i_ord)
    np.testing.assert_array_equal(np.asarray(got_post), np.asarray(i_ord))
    got_seq = rime_rows.gather_row(r_ord, jnp.asarray([[0, 2, 1]], jnp.int32), kind="gather_sum")
    np.testing.assert_array_equal(np.asarray(got_seq), np.zeros((1, 2), np.float32))


def test_dew_public_kernel_seams_emit_rime_composites():
    """Dew's public selectors emit `rime.*` composites across all supported row/norm/router/conv seams."""
    from dew.nn import activations, hyper_connections, linear, norms
    from dew.nn.kernels import generation, norm_swiglu, routed

    rng = np.random.default_rng(19302)
    x = jnp.asarray(rng.standard_normal((8, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (64,)), jnp.bfloat16)
    g = jnp.asarray(rng.standard_normal((8, 64)), jnp.bfloat16)
    u = jnp.asarray(rng.standard_normal((8, 64)), jnp.bfloat16)
    sk = jnp.asarray(rng.standard_normal((4, 4, 4)), jnp.float32)
    logits = jnp.asarray(rng.standard_normal((1, 16)), jnp.float32)
    tbl = jnp.asarray(rng.integers(0, 8, (4, 2)), jnp.int32)
    lanes = jnp.asarray(rng.standard_normal((4, 8, 64)), jnp.bfloat16)
    mix = jnp.asarray(rng.uniform(0.1, 0.4, (8, 4, 4)), jnp.float32)
    rate = jnp.asarray(rng.uniform(0.1, 0.4, (8, 4)), jnp.float32)
    xc = jnp.asarray(rng.standard_normal((2, 16, 128)), jnp.bfloat16)
    tc = jnp.asarray(rng.standard_normal((128, 1, 4)), jnp.float32)
    bc = jnp.asarray(rng.standard_normal((128,)), jnp.float32)

    def run_public(xi, wi, gi, ui, ski, xci, tci, bci):
        y_norm = norms.rms_normalized(
            xi, wi, 1e-6, jnp.bfloat16, scale_offset=False, scale_after_cast=False, fp32_statistics=True)
        y_sw = activations.gated_product("swiglu")(gi, ui)
        y_sk = hyper_connections.softmax_sinkhorn(ski, 4, 1e-6)
        yc = linear.causal_conv1d(xci, tci, activation=True, bias=bci, dtype=jnp.bfloat16)
        return y_norm, y_sw, y_sk, yc

    def run_seams(xi, wi, gi, ui, ski, lgi, tbi, lni, mxi, rti, xci, tci, bci):
        with generation.assumed("sm100"):
            y_norm, y_sw, y_sk, yc = run_public(xi, wi, gi, ui, ski, xci, tci, bci)
        y_bl = norm_swiglu.memory_blend(lni, mxi, rti, xi, lambda lane, m, r, t: lane, plan=None)
        rw, ri, rs, rc = router.routed(lgi, form=router.RouterForm(4), counted=True)
        yg = routed.gather_sum(xi, tbi)
        return y_norm, y_sw, y_sk, y_bl, rw, ri, rs, rc, yg, yc

    outs = _assert_emits_rime(
        run_seams, x, w, g, u, sk, logits, tbl, lanes, mix, rate, xc, tc, bc,
        expected_names={
            "row_norm_fwd", "swiglu", "sinkhorn", "mhc_stream_mix",
            "router", "gather_row", "depthwise_conv1d_fwd",
        })
    assert all(jnp.all(jnp.isfinite(o)) for o in outs if jnp.issubdtype(o.dtype, jnp.floating))

    # A CrossPassMemory's fp32 `total` beside bf16 `lanes` takes Rime's launch, whose planner admits a total
    # of its own dtype; a routed sum from a wider `initial` into its rows' dtype, which Rime's declines, runs
    # XLA's arithmetic.
    with generation.assumed("sm100"):
        mixed, _ = norm_swiglu.blend_kernel("auto", lanes, mix, rate, x.astype(jnp.float32))
        assert mixed == "rime", mixed
        with generation.chosen(routed_sum="rime"):
            assert routed.routed_kernel(x, tbl, initial=jnp.zeros((4, 64), jnp.float32)) == "xla"
    _check_seam_numerical_parity(rng, x, g, w)


def _seam_reference(x, inv_rms, weight, w, *, span: int):
    """The projection after a hyper-connection seam (row 19640) as its arithmetic reads: each row scaled by
    its stream's inverse RMS over the stream's `span` depths and the norm's weight, rounded to bf16, times `w`
    (`[width, depth]`) in fp32."""
    made = (x.astype(jnp.float32) * jnp.repeat(inv_rms, span, axis=1) * weight).astype(jnp.bfloat16)
    return made.astype(jnp.float32) @ w.astype(jnp.float32).T


def test_a_gemm_absorbs_an_rms_seams_inverse_rms_in_its_prologue_forward_and_backward():
    """Row 19640's consumer: the projection after a hyper-connection seam reads its rows scaled by each
    stream's inverse RMS (a `[rows, 4]` side in blocks of 128 depths, `axes.depth_blocks`) times the norm's
    weight, through its A program on `rime.gemm`; forward and backward match the reference of the same
    arithmetic, the side repeated over its depths as XLA's program reads it."""
    from dew._rime import hooks
    from dew.nn.kernels.axes import depth_blocks

    rows, streams, span, width = 32, 4, 128, 40
    depth = streams * span
    rng = np.random.default_rng(19640)
    x = jnp.asarray(rng.standard_normal((rows, depth)), jnp.bfloat16)
    inv_rms = jnp.asarray(0.5 + rng.random((rows, streams)), jnp.float32)
    weight = jnp.asarray(0.75 + rng.random(depth) * 0.5, jnp.float32)
    w = jnp.asarray(rng.standard_normal((width, depth)) * 0.1, jnp.bfloat16)
    # Each side's tile as the hook takes it at the program's tile: the blocks' inverse RMS one value a row.
    sides = [(jax.ShapeDtypeStruct((hooks.TILE[0], 1), jnp.float32), ("rows", depth_blocks(span))),
             (jax.ShapeDtypeStruct((hooks.TILE[1],), jnp.float32), ("depth",))]
    program = hooks.program(lambda tile, inv, scale: tile * inv * scale, 1, sides, ("rows", "depth"),
                            jnp.bfloat16, (jnp.bfloat16,)).text

    def project(x, inv_rms, weight, w):
        return rime_gemm.gemm(x, w, inv_rms, weight, prologue_a=program, output_dtype=jnp.float32)

    reference = functools.partial(_seam_reference, span=span)

    lowered = jax.jit(project).lower(x, inv_rms, weight, w)
    assert [call.name for call in kernel_calls(lowered) if call.kind == "rime"] == ["gemm"]
    assert_rows_near(np.asarray(jax.jit(project)(x, inv_rms, weight, w)),
                     np.asarray(reference(x, inv_rms, weight, w)), "rms seam forward", scaled=1e-2)
    cotangent = jnp.asarray(rng.standard_normal((rows, width)), jnp.float32)

    def pulled(f):
        return jax.jit(jax.grad(lambda *args: jnp.sum(f(*args) * cotangent), argnums=(0, 1, 2, 3)))

    for name, got, want in zip(("x", "inv_rms", "weight", "w"), pulled(project)(x, inv_rms, weight, w),
                               pulled(reference)(x, inv_rms, weight, w), strict=True):
        assert_rows_near(np.asarray(got, np.float32).reshape(got.shape[0], -1),
                         np.asarray(want, np.float32).reshape(want.shape[0], -1), f"rms seam d{name}",
                         scaled=2e-2)


@COMPILES_ON_CPU
def test_a_steps_flop_count_sizes_each_rime_launch_as_its_kind_counts_its_work():
    """A step's FLOP count (`instrumentation.step_flops`, MFU's) sizes each of Rime's launches by the work its
    composite states (`common.Work`), compiled for a B300: a projection and its gradients on Rime's GEMMs
    three products of 2 x rows x depth x width, exact (its kernel gradient one group of every row); a causal
    attention's forward, delta and backward the pairs its mask computes as a fused attention's are counted
    (`instrumentation.attention_work`: its forward one product at each width, its delta none, its backward
    two and the scores it recomputes, the hardware's alone; a sink's products-form delta the scores and `dP`
    it recomputes, the hardware's alone), never its decomposition's walk of the square;
    a selection's (QSA's: spans hiding keys, each query reading at most its budget, `reads`) the most its
    spans let it read, a bound; a grouped weight gradient each row's product once, a bound, never its
    decomposition's once a group. Every Rime launch went unsized and MFU counted none (row 20217)."""
    from dew.nn.kernels import gemm, generation
    from dew.telemetry.instrumentation import step_flops

    def counted(step, specs, launches, expected):
        # `step` compiled for a B300, its Rime launches as `launches` reads them, its count `expected`.
        with generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]):
            lowered = jax.jit(step).lower(*(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in specs))
            flops = step_flops(lowered.compile())
        launched = [call.name for call in kernel_calls(lowered) if call.kind == "rime"]
        assert launches(launched) and flops is not None, (launched, flops)
        assert (flops.model, flops.hardware, flops.unsized, flops.bounded) == expected, (launched, flops)

    rows, depth, width = 256, 128, 384

    def project(x, w):
        return gemm.gemm(x, w, None, transpose_rhs=True, out_dtype=jnp.float32,
                         precision=jax.lax.Precision.DEFAULT)

    def projected(x, w, cotangent):
        out, pull = jax.vjp(project, x, w)
        return out, *pull(cotangent)

    product = 2.0 * rows * depth * width
    counted(projected, (((rows, depth), jnp.bfloat16), ((width, depth), jnp.bfloat16),
                        ((rows, width), jnp.float32)), bool, (3 * product, 3 * product, 0, 0))

    batch, length, head = 4, 128, 64
    given = {"layout": "bhsd", "mask": "causal", "scale": 0.125}
    operands = [((batch, length, head), jnp.bfloat16)] * 4

    def three(launched):
        return launched.count("attention") == 3

    def attended(q, k, v, cotangent):
        out, lse, tail = rime_attention.attention_surface(q, k, v, **given)
        (delta,) = rime_attention.attention_surface_delta(q, k, v, cotangent, out, lse, tail, **given)
        return out, *rime_attention.attention_surface_backward(q, k, v, cotangent, lse, tail, delta, **given)

    pairs = 2.0 * batch * (length * (length + 1) // 2)
    forward = pairs * (head + head)
    counted(attended, operands, three, (3 * forward, 3 * forward + pairs * head, 0, 0))

    def sunk(q, k, v, cotangent, sinks):
        out, lse, tail = rime_attention.attention_surface(q, k, v, sinks=sinks, **given)
        (delta,) = rime_attention.attention_surface_delta(q, k, v, cotangent, out, lse, tail, products=True,
                                                          **given)
        return out, *rime_attention.attention_surface_backward(q, k, v, cotangent, lse, tail, delta, **given)

    counted(sunk, [*operands, ((1,), jnp.float32)], three, (3 * forward, 4 * forward + pairs * head, 0, 0))

    reads = 32

    def selected(q, k, v, cotangent, start, end, *, fill=None):
        bounds = dict(given, spans=rime_attention.Spans(start, end), reads=reads, reached=(reads - 1, 0),
                      fill=fill)
        out, lse, tail = rime_attention.attention_surface(q, k, v, **bounds)
        (delta,) = rime_attention.attention_surface_delta(q, k, v, cotangent, out, lse, tail,
                                                          products=fill is not None, **bounds)
        return out, *rime_attention.attention_surface_backward(q, k, v, cotangent, lse, tail, delta, **bounds)

    chosen = 2.0 * batch * sum(min(query + 1, reads) for query in range(length))
    hardware = 3 * chosen * (head + head) + chosen * head
    selected_specs = [*operands, *[((batch, length), jnp.int32)] * 2]
    counted(selected, selected_specs, three, (3 * chosen * (head + head), hardware, 0, hardware))
    square = 2.0 * batch * length * length
    full = square * (head + head)
    counted(lambda *xs: selected(*xs, fill=0.0), selected_specs, three,
            (3 * full, 4 * full + square * head, 0, 0))

    tokens, columns, groups = 512, 128, 4
    product = 2.0 * tokens * depth * columns
    counted(lambda a, b, offsets: rime_gemm.grouped_tgmm(a, b, offsets),
            (((tokens, depth), jnp.bfloat16), ((tokens, columns), jnp.bfloat16), ((groups + 1,), jnp.int32)),
            lambda launched: launched == ["grouped_tgmm"], (product, product, 0, product))


def _check_sm103_post35_native_contracts() -> None:
    """Verify post35 native sm103 contracts: masked decode step, host S(5) intermediates, and S(7) EP GEMM."""
    from jax.experimental.compute_on import compute_on
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.nn import linear
    from dew.nn.kernels import assembled, generation
    from dew.training import MeshSpec

    gpu1 = generation.compile_only_gpus("sm103", 1, 2**36)
    mesh1 = jax.sharding.Mesh(np.asarray(gpu1), ("data",))
    step_specs = (
        jax.ShapeDtypeStruct((2, 2, 16, 16), jnp.float32),
        *(jax.ShapeDtypeStruct((2, 2, 16), jnp.bfloat16),) * 3,
        *(jax.ShapeDtypeStruct((2, 2), jnp.float32),) * 2,
        jax.ShapeDtypeStruct((2,), jnp.bool_),
    )
    with jax.set_mesh(mesh1), generation.assumed("sm103"):
        act_bins = [b for b in assembled.binaries(jax.jit(
            lambda h, q, k, v, g, b, act: linear.decode_step(linear.STEP, h, q, k, v, g, b, act)
        ).lower(*step_specs).compile()) if b.kind == "rime"]
    assert act_bins and all(b.frame == 0 for b in act_bins), act_bins

    h_sharding = NamedSharding(mesh1, P(), memory_kind="pinned_host")
    h_spec = jax.ShapeDtypeStruct((1024, 256), jnp.float32, sharding=h_sharding)
    on_host = compute_on(compute_type="device_host", out_memory_spaces=jax.memory.Space.Host)
    h_mul = on_host(lambda x: x * jnp.float32(2.0))
    h_add = on_host(lambda x, y: x + y)
    h_mem = jax.jit(
        lambda t: h_add(h_mul(t), t), in_shardings=h_sharding, out_shardings=h_sharding,
    ).lower(h_spec).compile().memory_analysis()
    assert h_mem is not None and h_mem.temp_size_in_bytes < (1024 * 256 * 4) // 4, h_mem

    mesh2 = MeshSpec(fsdp=2).build(generation.compile_only_gpus("sm103", 2, 2**36))
    s_row = NamedSharding(mesh2, P("fsdp", None))
    s_off = NamedSharding(mesh2, P("fsdp"))
    ep_in_specs = (P("fsdp", None), P("fsdp", None), *(P("fsdp"),) * 4, P())
    ep_bins = [b for b in assembled.binaries(jax.jit(
        lambda x, o, io_, ss_, oo_, rs_, w: jax.shard_map(
            lambda xl, ol, a, b_, c, d, wl: rime_gemm.gemm(
                jax.lax.ragged_all_to_all(xl, ol, a, b_, c, d, axis_name="fsdp"),
                wl, b_layout="kn", output_dtype=jnp.bfloat16, explicit=True),
            mesh=mesh2, in_specs=ep_in_specs, out_specs=P("fsdp", None),
        )(x, o, io_, ss_, oo_, rs_, w)
    ).lower(
        jax.ShapeDtypeStruct((256, 128), jnp.bfloat16, sharding=s_row),
        jax.ShapeDtypeStruct((256, 128), jnp.bfloat16, sharding=s_row),
        *(jax.ShapeDtypeStruct((4,), jnp.int32, sharding=s_off),) * 4,
        jax.ShapeDtypeStruct((128, 128), jnp.bfloat16, sharding=NamedSharding(mesh2, P())),
    ).compile()) if b.kind == "rime"]
    assert ep_bins and all(b.frame == 0 for b in ep_bins), ep_bins


@COMPILES_ON_CPU
@pytest.mark.mesh(devices=2)
def test_pipelined_bf16_compile_ahead_on_sm103_stages_rime_composites():
    """Pipelined 4-layer bf16 `compile_ahead` on `MeshSpec(stage=2)` compiles plain & scanned,
    emits native compiled Rime forward+backward launches in stage-local sm103 programs, and holds
    gradient parity. Its heads are 16 wide (4 over 2 of a 64-wide model): Rime's attention plans
    heads in steps of 16."""
    import optax
    from flax import linen as nn
    from kernel_compile import native_kernels
    from model_support import TINY_DECODER
    from test_frontier_composition import lowered_step
    from token_support import token_rows

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import assembled, generation, norm_swiglu
    from dew.objectives.lm import LMObjective
    from dew.registry import models
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.ahead import compile_ahead

    mesh = MeshSpec(stage=2).build(generation.compile_only_gpus("sm103", 2, 2**36))
    model = models.build(
        "causal_transformer", vocab_size=96,
        **{**TINY_DECODER, "emb_features": 64, "num_layers": 4, "dtype": "bfloat16"}, num_kv_heads=2)
    batch = token_rows(96, 8, 17)
    for scan_mode in ("plain", "scanned"):
        trainer = Trainer(
            LMObjective(model, 16), optax.adam(1e-3), key=jax.random.key(0), mesh=mesh,
            layout=Layout(min_shard=256), microbatches=2)
        with generation.routes() as routes, generation.chosen(layer_scan=scan_mode, attention="rime"):
            ahead = compile_ahead(trainer, batch)
        assert ahead.starts, scan_mode
        selected = {(route.choice, route.kernel) for route in routes}
        assert ("gated_mlp", "fused") in selected and ("grouped_matmul", "rime") in selected, (
            scan_mode, selected)
        for spec in (MeshSpec(), MeshSpec(stage=2)):
            with generation.chosen(layer_scan=scan_mode, attention="rime"):
                step_lowered = lowered_step(model, "sm103", 2, spec, 16)
            step_compiled = step_lowered.compile()
            rime_bins = [b for b in assembled.binaries(step_compiled) if b.kind == "rime"]
            # Each compiled program runs the norm's forward and its adjoint and the products' kernel gradient
            # as Rime's native launches (`native_kernels`), none inlined as its portable decomposition, every
            # binary at frame zero.
            native = native_kernels(rime_bins)
            assert {"rime_rows_rmsnorm_fwd", "rime_rows_rmsnorm_bwd", "rime_tgmm"} <= native, (
                scan_mode, spec, native)
            assert all(b.frame == 0 for b in rime_bins), (scan_mode, spec, rime_bins)

    _check_sm103_post35_native_contracts()

    tokens = jnp.asarray(batch["text"][:, :-1])

    def step_loss(variables):
        logits = model.apply(variables, tokens, train=False)
        assert isinstance(logits, jax.Array)
        return jnp.mean(logits.astype(jnp.float32) ** 2)

    xla_other = {
        "layer_scan": "scanned", "attention": "xla", "rms_norm": "xla", "grouped_matmul": "xla",
        "gemm_epilogue": "xla", "gated_mlp": "apart", "gate_up": "apart",
        "qkv": "apart",
    }

    def check_mesh_parity(run_mesh, tag: str, *, require_composites: bool) -> None:
        with (jax.set_mesh(run_mesh), nn.logical_axis_rules(DEFAULT_RULES),
              generation.assumed("sm103"), generation.routes() as cpu_routes,
              generation.chosen(**xla_other)):
            params = model.init(jax.random.key(0), tokens, train=False)
            vg = jax.jit(jax.value_and_grad(step_loss))
            if require_composites:
                lowered = vg.lower(params)
                rime_swiglu = [call for call in kernel_calls(lowered)
                               if call.kind == "rime" and call.name == "swiglu"]
                assert len(rime_swiglu) >= 2, (cpu_routes, kernel_calls(lowered))
            rime_loss, rime_grads = vg(params)
        with (jax.set_mesh(run_mesh), nn.logical_axis_rules(DEFAULT_RULES),
              generation.assumed("sm103"), generation.chosen(**{**xla_other, "swiglu": "xla"})):
            ref_loss, ref_grads = jax.jit(jax.value_and_grad(step_loss))(params)
        assert_rows_near(
            np.asarray(rime_loss, np.float32).reshape(1, 1),
            np.asarray(ref_loss, np.float32).reshape(1, 1), f"{tag}_loss", scaled=2e-2)
        for idx, (got, want) in enumerate(zip(
            jax.tree.leaves(rime_grads), jax.tree.leaves(ref_grads), strict=True,
        )):
            assert_rows_near(
                np.asarray(got, np.float32).reshape(-1, 1),
                np.asarray(want, np.float32).reshape(-1, 1), f"{tag}_grad_{idx}", scaled=5e-2)

    # Data-parallel and pipelined `MeshSpec(stage=2)` scanned decoder: verify `rime.swiglu`
    # fwd+bwd composites and gradient parity across size-1 stage `vmap`.
    check_mesh_parity(MeshSpec().build(jax.devices("cpu")[:2]), "data", require_composites=True)
    check_mesh_parity(MeshSpec(stage=2).build(jax.devices("cpu")[:2]), "stage", require_composites=True)

    x_spec = jax.ShapeDtypeStruct((4, 64), jnp.bfloat16)
    w_spec = jax.ShapeDtypeStruct((64,), jnp.bfloat16)
    with generation.assumed("sm103"):
        assert norm_swiglu.rms_kernel(
            "auto", x_spec, w_spec, jnp.bfloat16, fp32_statistics=True) == "rime"
        assert norm_swiglu.swiglu_kernel("auto", x_spec, x_spec) == "rime"


def test_explicit_row_sharded_summed_paired_and_mapped_sides():
    """Explicit 2-device row-sharded GEMMs preserve transposed `SUMMED` output specs and carry `paired`
    matrices onto Rime. Vmapped rank-1 bias and `depth_blocks(32)` sides preserve rank/group expansion."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.nn.kernels import axes, fused_gemm, gemm, generation
    from dew.nn.kernels._gemm.hooks import ColumnLocal, StatedEpilogue
    from dew.nn.kernels.hooks import Hook, Side

    rng = np.random.default_rng(20528)
    gpus = generation.compile_only_gpus("sm103", 2)
    mesh = Mesh(np.array(gpus), ("data",), axis_types=(AxisType.Explicit,))
    row_s = NamedSharding(mesh, P("data", None))
    rep_s = NamedSharding(mesh, P(None, None))
    x_s = jax.ShapeDtypeStruct((256, 64), jnp.bfloat16, sharding=row_s)
    w_s = jax.ShapeDtypeStruct((64, 128), jnp.bfloat16, sharding=rep_s)
    sq_ep = ColumnLocal(StatedEpilogue(
        lambda acc: (acc.astype(jnp.bfloat16), jnp.square(acc)),
        out_forms=(None, fused_gemm.SUMMED)), rows_local=True)

    with generation.assumed("sm103"), jax.set_mesh(mesh):
        with generation.chosen(grouped_matmul="rime"):
            sum_fn = jax.jit(lambda a, b: gemm.gemm(
                a, b, epilogue=Hook(sq_ep, ()), out_dtype=jnp.bfloat16,
                out_dtypes=(jnp.bfloat16, jnp.float32), precision=jax.lax.Precision.DEFAULT))
            y_out, s_out = jax.eval_shape(sum_fn, x_s, w_s)
            assert y_out.shape == (256, 128) and y_out.sharding.spec == P("data", None), y_out
            assert s_out.shape == (4, 256) and s_out.sharding.spec == P(None, "data"), s_out
            sum_low = sum_fn.lower(x_s, w_s)
            assert any(c.kind == "rime" and c.name.split("__")[0] == "gemm" for c in kernel_calls(sum_low))

            pair_fn = jax.jit(lambda a, b1, b2: gemm.gemm(
                a, b1, paired=b2, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16, jnp.bfloat16)))
            pair_low = pair_fn.lower(x_s, w_s, w_s)
            assert any(c.kind == "rime" and c.name.split("__")[0] == "gemm" for c in kernel_calls(pair_low))
        auto_low = jax.jit(lambda a, b1, b2: gemm.gemm(
            a, b1, paired=b2, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16, jnp.bfloat16))).lower(
                x_s, w_s, w_s)
        assert any(c.kind == "rime" and c.name.split("__")[0] == "gemm" for c in kernel_calls(auto_low))

    bx = jnp.asarray(rng.standard_normal((4, 16, 64)) / 8, jnp.bfloat16)
    bw = jnp.asarray(rng.standard_normal((4, 64, 128)) / 8, jnp.bfloat16)
    bias_1d = jnp.asarray(rng.standard_normal((4, 128)) / 4, jnp.float32)
    b_scale = jnp.asarray(rng.uniform(0.5, 1.5, (4, 1, 2)), jnp.float32)
    bias_ep = ColumnLocal(
        lambda acc, b: acc + jax.lax.broadcast_in_dim(b, acc.shape, (1,)), rows_local=True)
    pro_blk = ColumnLocal(lambda a, sc: a * sc, rows_local=True)
    with generation.assumed("sm103"):
        got_b = jax.vmap(lambda a, b, bi: gemm.gemm(
            a, b, epilogue=Hook(bias_ep, (Side(bi, ("columns",)),)), out_dtype=jnp.float32,
            precision=jax.lax.Precision.DEFAULT))(bx, bw, bias_1d)
        got_s = jax.vmap(lambda a, b, sc: gemm.gemm(
            a, b, prologue=Hook(pro_blk, (Side(sc, (None, axes.depth_blocks(32))),)),
            out_dtype=jnp.float32, precision=jax.lax.Precision.DEFAULT))(bx, bw, b_scale)
    want_b = jnp.einsum("bmk,bkn->bmn", bx.astype(jnp.float32), bw.astype(jnp.float32)) + bias_1d[:, None, :]
    want_s = jnp.einsum("bmk,bkn->bmn",
                        bx.astype(jnp.float32) * jnp.repeat(b_scale, 32, axis=-1),
                        bw.astype(jnp.float32))
    assert_rows_near(np.asarray(got_b, np.float64).reshape(-1, 128),
                     np.asarray(want_b, np.float64).reshape(-1, 128), "vmapped rank-1 bias", scaled=2e-2)
    assert_rows_near(np.asarray(got_s, np.float64).reshape(-1, 128),
                     np.asarray(want_s, np.float64).reshape(-1, 128), "vmapped depth_blocks", scaled=2e-2)
    _assert_nonleading_rows_paired_and_vmapped_squeeze(rng)


def _assert_nonleading_rows_paired_and_vmapped_squeeze(rng):
    """Non-leading `'rows'` sides split on Explicit 2-device meshes, single-launch `paired` (`b_parts=2`)
    composites verify exact input/weight gradients, and vmapped hooks preserve singleton dims and
    non-leading row axes."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels._gemm.hooks import ColumnLocal
    from dew.nn.kernels.hooks import Hook, Side

    gpus = generation.compile_only_gpus("sm103", 2)
    mesh = Mesh(np.array(gpus), ("data",), axis_types=(AxisType.Explicit,))
    x_s = jax.ShapeDtypeStruct((256, 64), jnp.bfloat16, sharding=NamedSharding(mesh, P("data", None)))
    w_s = jax.ShapeDtypeStruct((64, 128), jnp.bfloat16, sharding=NamedSharding(mesh, P(None, None)))
    nl_s = jax.ShapeDtypeStruct((1, 256), jnp.float32, sharding=NamedSharding(mesh, P(None, "data")))
    nl_ep = ColumnLocal(lambda acc, scale: acc * scale.reshape(-1, 1), rows_local=True)

    def _assert_single_paired_gemm(lowered):
        gemm_calls = [c for c in kernel_calls(lowered)
                      if c.kind == "rime" and c.name.split("__")[0] == "gemm"]
        assert len(gemm_calls) == 1, gemm_calls
        assert len(gemm_calls[0].signature[0]) == 3, gemm_calls[0].signature
        assert len(gemm_calls[0].signature[1]) == 2, gemm_calls[0].signature

    with generation.assumed("sm103"), jax.set_mesh(mesh):
        with generation.chosen(grouped_matmul="rime"):
            nl_fn = jax.jit(lambda a, b, s: gemm.gemm(
                a, b, epilogue=Hook(nl_ep, (Side(s, (None, "rows")),)), out_dtype=jnp.bfloat16,
                precision=jax.lax.Precision.DEFAULT))
            nl_low = nl_fn.lower(x_s, w_s, nl_s)
            assert any(c.kind == "rime" and c.name.split("__")[0] == "gemm" for c in kernel_calls(nl_low))
            pair_fn = jax.jit(lambda a, b1, b2: gemm.gemm(
                a, b1, paired=b2, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16, jnp.bfloat16)))
            _assert_single_paired_gemm(pair_fn.lower(x_s, w_s, w_s))
        auto_low = jax.jit(lambda a, b1, b2: gemm.gemm(
            a, b1, paired=b2, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16, jnp.bfloat16))).lower(
                x_s, w_s, w_s)
        _assert_single_paired_gemm(auto_low)

    px = jnp.asarray(rng.standard_normal((32, 64)) / 8, jnp.bfloat16)
    pw1 = jnp.asarray(rng.standard_normal((64, 128)) / 8, jnp.bfloat16)
    pw2 = jnp.asarray(rng.standard_normal((64, 128)) / 8, jnp.bfloat16)
    pg1 = jnp.asarray(rng.standard_normal((32, 128)) / 8, jnp.float32)
    pg2 = jnp.asarray(rng.standard_normal((32, 128)) / 8, jnp.float32)

    def _pair_loss(a, b1, b2):
        y1, y2 = gemm.gemm(a, b1, paired=b2, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16, jnp.bfloat16))
        return jnp.sum(y1.astype(jnp.float32) * pg1 + y2.astype(jnp.float32) * pg2), (y1, y2)

    def _pair_ref(a, b1, b2):
        y1 = (a.astype(jnp.float32) @ b1.astype(jnp.float32)).astype(jnp.bfloat16)
        y2 = (a.astype(jnp.float32) @ b2.astype(jnp.float32)).astype(jnp.bfloat16)
        return jnp.sum(y1.astype(jnp.float32) * pg1 + y2.astype(jnp.float32) * pg2), (y1, y2)

    with generation.assumed("sm103"):
        (_, (py1, py2)), (pdx, pdw1, pdw2) = jax.jit(
            jax.value_and_grad(_pair_loss, argnums=(0, 1, 2), has_aux=True))(px, pw1, pw2)
    (_, (ry1, ry2)), (rdx, rdw1, rdw2) = jax.jit(
        jax.value_and_grad(_pair_ref, argnums=(0, 1, 2), has_aux=True))(px, pw1, pw2)
    for label, got, want in (("y1", py1, ry1), ("y2", py2, ry2), ("dx", pdx, rdx),
                             ("dw1", pdw1, rdw1), ("dw2", pdw2, rdw2)):
        assert_rows_near(np.asarray(got, np.float64), np.asarray(want, np.float64),
                         f"paired {label}", scaled=2e-2)

    bx = jnp.asarray(rng.standard_normal((4, 16, 64)) / 8, jnp.bfloat16)
    bw = jnp.asarray(rng.standard_normal((4, 64, 128)) / 8, jnp.bfloat16)
    bias_2d = jnp.asarray(rng.standard_normal((4, 1, 128)) / 4, jnp.float32)
    row_scale = jnp.asarray(rng.uniform(0.5, 1.5, (4, 1, 16)), jnp.float32)
    squeeze_ep = ColumnLocal(lambda acc, b, rs: acc * rs.T + b.squeeze(0), rows_local=True)
    with generation.assumed("sm103"):
        got_sq = jax.vmap(lambda a, b, bi, rs: gemm.gemm(
            a, b, epilogue=Hook(squeeze_ep, (Side(bi, (None, "columns")), Side(rs, (None, "rows")))),
            out_dtype=jnp.float32, precision=jax.lax.Precision.DEFAULT))(bx, bw, bias_2d, row_scale)
    base_b = jnp.einsum("bmk,bkn->bmn", bx.astype(jnp.float32), bw.astype(jnp.float32))
    want_sq = base_b * jnp.swapaxes(row_scale, 1, 2) + bias_2d
    assert_rows_near(np.asarray(got_sq, np.float64).reshape(-1, 128),
                     np.asarray(want_sq, np.float64).reshape(-1, 128),
                     "vmapped squeeze bias + non-leading rows", scaled=2e-2)


GEMM_FAMILY = frozenset({
    "rime.gemm", "rime.grouped_gmm", "rime.grouped_tgmm", "rime.batched_gemm",
    "rime.splitk_gemv", "rime.linear_ce", "rime.linear_ce_merge",
})


def _composite_accurate_flags(lowered, family: frozenset[str] = GEMM_FAMILY) -> list[tuple[str, bool]]:
    """Return `(composite_name, accurate)` for every Rime composite of `family` in `lowered`, one stating no
    `accurate` Rime's default, False."""
    from jax._src.lib.mlir import ir

    from dew.nn.kernels.lowered import reached_operations, rime_launch

    def read(op):
        name = rime_launch(op)
        if name not in family:
            return None
        stated = ir.DictAttr(op.attributes["composite_attributes"])
        attrs = {stated[i].name: stated[i].attr for i in range(len(stated))}
        return name, bool(ir.BoolAttr(attrs["accurate"]).value) if "accurate" in attrs else False

    return reached_operations(lowered, read)


CHUNK_LAUNCHES = frozenset(f"rime.recurrence_chunk_{stage}"
                           for stage in ("wu", "h", "o", "wu_bwd", "bwd_dq_dh", "bwd_wy_key"))


@COMPILES_ON_CPU
def test_every_rime_family_takes_the_runs_forms_unless_its_call_states_its_own():
    """A launch whose Rime schema states `accurate` takes the run's forms where its emitter states none: under
    `Numerics(forms="accurate")` a Qwix int8 model's softcapped attention on Rime's quantized launch,
    planned for an sm103 (`attention_quantized`), the chunked delta rule's six launches forward and backward
    (`rime_delta.local_rule`) and the rows family's SwiGLU and Sinkhorn each way (`rows_dispatch`) state
    `accurate=True`, under the fast forms False; an `accurate` its call states wins under either."""
    from flax import linen as nn
    from kernel_compile import lowered_for

    from dew._rime import rows_dispatch
    from dew.nn import attention
    from dew.nn.kernels import generation, rime_delta
    from dew.nn.numerics import Numerics
    from dew.quantization import Quantization

    class Attending(nn.Module):
        @nn.compact
        def __call__(self, query, key, value):
            return attention.scaled_dot_product_attention(query, key, value, implementation="rime",
                                                          causal=True, softcap=30.0)

    model = Quantization().apply(Attending())
    tokens = jax.ShapeDtypeStruct((1, 128, 2, 64), jnp.bfloat16)
    variables = jax.eval_shape(model.init, jax.random.key(0), tokens, tokens, tokens)

    length, heads, width = 128, 2, 64
    keys = jax.ShapeDtypeStruct((1, length, 1, width), jnp.bfloat16)
    values = jax.ShapeDtypeStruct((1, length, heads, width), jnp.bfloat16)
    gates = jax.ShapeDtypeStruct((1, length, heads), jnp.float32)
    state = jax.ShapeDtypeStruct((1, heads, width, width), jnp.float32)

    def trained(query, key, value, decay, beta, memory):
        rule = functools.partial(rime_delta.local_rule, scale=width ** -0.5)
        outputs, pulled = jax.vjp(rule, query, key, value, decay, beta, memory)
        return pulled(outputs)

    rows = jax.ShapeDtypeStruct((8, 64), jnp.bfloat16)
    logits = jax.ShapeDtypeStruct((2, 4, 4), jnp.float32)

    def rowwise(gate, up, cotangent, scores, pulled):
        return (rows_dispatch.rime_swiglu_fwd(gate, up), rows_dispatch.rime_swiglu_bwd(gate, up, cotangent),
                rows_dispatch.rime_sinkhorn_fwd(scores, 4, 4, 1e-6),
                rows_dispatch.rime_sinkhorn_bwd(scores, pulled, 4, 4, 1e-6))

    def stated(gate, up, query, want):
        return (rime_rows.swiglu(gate, up, accurate=not want),
                rime_attention.attention_surface(query, query, query, scale=0.125, accurate=not want)[0])

    for forms, want in (("fast", False), ("accurate", True)):
        with generation.run_precision(Numerics(forms=forms)):
            lowered = (
                ("quantized attention", lowered_for(lambda held, q, k, v: model.apply(held, q, k, v),
                                                   (variables, tokens, tokens, tokens), "sm103"),
                 {("rime.attention", want)}),
                ("chunked delta rule", jax.jit(trained).lower(keys, keys, values, gates, gates, state),
                 {(name, want) for name in CHUNK_LAUNCHES}),
                ("rows", jax.jit(rowwise).lower(rows, rows, rows, logits, logits),
                 {("rime.swiglu", want), ("rime.sinkhorn", want)}),
                ("stated", jax.jit(functools.partial(stated, want=want)).lower(rows, rows, tokens),
                 {("rime.swiglu", not want), ("rime.attention", not want)}),
            )
        for label, program, expected in lowered:
            found = _composite_accurate_flags(program, frozenset(name for name, _ in expected))
            assert set(found) == expected, (forms, label, found)
