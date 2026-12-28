"""Behavioral end-to-end tests for `dew._rime.composites`: StableHLO emission + f64 parity.

Verifies that all 35 Stage 4 `rime.*` composites (1) emit exact `stablehlo.composite` ops
visible through `dew.nn.kernels.lowered.kernel_calls` with `kind == "rime"`, and (2) produce
numerically accurate forward and backward outputs through their portable JAX decompositions
and Dew's routed kernel seams (`router`, `routed`, `norm_swiglu`, `sparse_selection`, `short_conv`).
"""

from __future__ import annotations

import collections
import functools
import itertools
import math
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from jax.core import ShapedArray
from reference_error import assert_rows_near

from dew._rime import composites
from dew.nn.kernels import router
from dew.nn.kernels.lowered import kernel_calls
from dew.telemetry import hlo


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
        y, stream, msq = composites.row_norm_fwd(
            xi, kind="rmsnorm", weight=wi, branch=bi, gate=gi,
            residual="add", gate_form="gate_after", gate_activation="silu", eps=1e-6)
        dx, dgate, dw = composites.row_norm_bwd(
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
        ya = composites.swiglu(g, u, layout="apart", backward=False)
        dga, dua = composites.swiglu(g, u, d, layout="apart", backward=True)
        yp = composites.swiglu(gu, layout="packed", backward=False)
        dgp = composites.swiglu(gu, d, layout="packed", backward=True)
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
            lambda g, u, d: (composites.swiglu(g, u, layout="apart", backward=False),
                             *composites.swiglu(g, u, d, layout="apart", backward=True)),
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
        yc, _rd, msq = composites.mhc_collapsed_norm(s, p, wt, streams=4, backward=False)
        dst, dpr, dwc = composites.mhc_collapsed_norm(s, p, yc, msq, wt, streams=4, backward=True)
        sm = composites.mhc_stream_mix(s, m, r, b, kind="mhc_residual_mix", streams=4, backward=False)
        dsm, dbr = composites.mhc_stream_mix(sm, m, r, kind="mhc_residual_mix", streams=4, backward=True)
        sh = composites.sinkhorn(lg, dim=4, iters=6, backward=False, eps=1e-6)
        dsh = composites.sinkhorn(lg, sh, dim=4, iters=6, backward=True, eps=1e-6)
        (ms,) = composites.mixed_sources(s, jnp.eye(8, dtype=jnp.float32), q, st0, kind="mixture", sources=4,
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
        return composites.mixed_sources(*operands, kind="mixture" if bias is None else "anchored",
                                        sources=sources, table_rows=rows, has_known=True, has_valid=True,
                                        shifted=state is not None, scaled=True)

    (found,) = _assert_emits_rime(read, values, query, starts, known, valid, *extra,
                                  expected_names={"mixed_sources"})
    if not anchored:
        # On a CUDA target outside `planned(...)`, a declined composite raises `CompositeDeclined`
        # instead of silently emitting a composite XLA would inline, while `declined(...)` still
        # reports the refusal cleanly without raising.
        def declined_call(x):
            return composites.block_quantize(x, format="nvfp4", tensor_scale=1.0)

        with monkeypatch.context() as patched:
            patched.setattr(rows_dispatch, "target_sm", lambda: "sm_80")
            probe_x = jnp.zeros((16, 64), jnp.bfloat16)
            reason = composites.declined("sm_80", declined_call, probe_x)
            assert reason is not None and "rime.block_quantize" in reason, repr(reason)
            with pytest.raises(composites.CompositeDeclined) as declined_err:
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
            lambda v, q, s: composites.mixed_sources(v, jnp.eye(1, dtype=jnp.float32), q, s, kind="mixture",
                                                     sources=2, table_rows=1, scaled=False),
            jnp.asarray([[1.0, 3.0]], jnp.float32), jnp.zeros((1, 1), jnp.float32),
            jnp.asarray([1.0, 0.0], jnp.float32), expected_names={"mixed_sources"})
        assert_rows_near(np.asarray(two), np.ones((1, 1)), "mixed_sources_two", scaled=1e-6)


def _check_rows_quant_and_chain(rng: np.random.Generator) -> None:
    x = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (64,)), jnp.bfloat16)
    branch = jnp.asarray(rng.standard_normal((16, 64)), jnp.bfloat16)
    x_q = jnp.asarray(rng.standard_normal((16, 128)), jnp.bfloat16)
    logits_r = jnp.asarray(rng.standard_normal((1, 16)), jnp.float32)
    tbl = jnp.asarray(rng.integers(0, 16, (8, 4)), jnp.int32)
    rw = jnp.asarray(rng.uniform(0.1, 1.0, (8, 4)), jnp.float32)
    rounded = composites.row_chain(x, reduce="none", pre_ops="bias_const:0.1;cast_round_io",
                                   post_ops="exp2", out_dtype=jnp.float32)
    expected = (x.astype(jnp.float32) + jnp.float32(0.1)).astype(x.dtype)
    np.testing.assert_array_equal(rounded, jnp.exp2(expected.astype(jnp.float32)))
    scan_a = jnp.asarray(rng.uniform(0.5, 0.99, (4, 128)), jnp.float32)
    scan_b = jnp.asarray(rng.standard_normal((4, 128)), jnp.float32)

    def run_misc(xq, lr, t, rw_, sa, sb, xi, wi, bi):
        mc, ms = composites.block_quantize(xq, format="mxfp8")
        fc, fs = composites.block_quantize(xq, format="nvfp4", tensor_scale=0.25)
        r_w, r_i, r_s, r_c = router.routed(lr, form=router.RouterForm(4), counted=True)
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
        })
    assert misc_outs[0].dtype == jnp.float8_e4m3fn and misc_outs[2].dtype == jnp.uint8
    # A routed sum of bf16 rows from an f32 initial into f32: its terms summed in f32 and rounded once.
    initial = jnp.asarray(rng.standard_normal((8, 64)), jnp.float32)
    (wide,) = _assert_emits_rime(
        lambda xi, t, w_, i0: (composites.gather_row(xi, t, kind="gather_sum", weights=w_, initial=i0,
                                                     dtype=jnp.float32),),
        x, tbl, rw, initial, expected_names={"gather_row"})
    assert wide.dtype == jnp.float32
    summed = np.asarray(initial, np.float64) + np.einsum(
        "tk,tkd->td", np.asarray(rw, np.float64), np.asarray(x, np.float64)[np.asarray(tbl)])
    assert_rows_near(np.asarray(wide), summed.astype(np.float32), "gather_sum_bf16_to_f32", scaled=1e-5)
    assert misc_outs[7].shape == (16,) and int(jnp.sum(misc_outs[7])) == 4
    neg_sub = jnp.full((1, 32), jnp.float32(-1e-45), dtype=jnp.float32)
    neg_codes, neg_scales = jax.jit(lambda a: composites.block_quantize(a, format="mxfp8"))(neg_sub)
    assert np.all(np.asarray(neg_codes).view(np.uint8) == 0x80)
    assert np.all(np.asarray(neg_scales) == 0)
    qa, sa = composites.block_quantize(x_q, format="mxfp8")
    qb, sb = composites.block_quantize(x_q, format="mxfp8")
    y_mx = jax.jit(lambda a, b, s0, s1: composites.gemm(
        a, b, s0, s1, scale_mode="mxfp8", output_dtype=jnp.float32))(qa, qb, sa, sb)
    ref_mx = np.asarray(x_q, np.float32) @ np.asarray(x_q, np.float32).T
    assert_rows_near(np.asarray(y_mx), ref_mx, "gemm_mxfp8", scaled=0.15)
    fa, sfa = composites.block_quantize(x_q, format="nvfp4", tensor_scale=0.5)
    fb, sfb = composites.block_quantize(x_q, format="nvfp4", tensor_scale=0.5)
    y_fp4 = jax.jit(lambda a, b, s0, s1: composites.gemm(
        a, b, s0, s1, scale_mode="nvfp4", output_dtype=jnp.float32))(fa, fb, sfa, sfb) * 0.25
    assert_rows_near(np.asarray(y_fp4), ref_mx, "gemm_nvfp4", scaled=0.35)


def test_all_rows_and_pointwise_rime_composites_emit_and_match_f64():
    """Rows/pointwise family (13 composites + generic reduction): each emitted as StableHLO, the forward
    values held to float64 where stated (the gated norm, quantization, GEMM; a SwiGLU of two dtypes, its
    gradients and their dtypes too). The backward's parity with a
    drawn cotangent is the public check-1 flows': tests/norm_swiglu_matrix.py's norms (the gated and the
    collapsed hyper-connection read among them) on one device and sharded, tests/sinkhorn_matrix.py, and the
    memory blend's Rime launch against XLA's mix (`test_rime_decode`'s blend contract)."""
    rng = np.random.default_rng(19300)
    _check_rows_norms_and_mhc(rng)
    _check_rows_quant_and_chain(rng)


def _check_gemm_and_attention_composites(rng: np.random.Generator) -> None:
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
        mv_o = composites.splitk_gemv(xmv, wg, rts, routed=True)
        m_t, l_t, t_t, r_t = composites.linear_ce(ai, wce, tg, requested_tile_n=32)
        loss, pk, ms, rs = composites.linear_ce_merge(m_t, l_t, t_t, r_t, tg, vocab_size=48)
        return g0, gg, gt, mv_o, loss, pk, ms, rs, m_t

    gemm_outs = _assert_emits_rime(
        run_gemm, a, b, w_g, offsets, routes, x_mv, w_ce, targets, a_tg,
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
        o3, lse3, t3 = composites.attention_surface(q3i, k3i, v3i, layout="bhsd", mask="causal",
                                                    scale=0.125, softcap=30.0)
        given3 = {"layout": "bhsd", "mask": "causal", "scale": 0.125, "softcap": 30.0}
        rounded = o3.astype(q3i.dtype)
        (d3,) = composites.attention_surface_delta(q3i, k3i, v3i, rounded, o3, lse3, t3, **given3)
        dq3, dk3, dv3 = composites.attention_surface_backward(q3i, k3i, v3i, rounded, lse3, t3, d3,
                                                              **given3)
        cache = composites.DecodeCache(k4i, v4i)
        od, lsed = composites.attention_decode_direct(q4i, cache, lens, sinks=snk, scale=0.125, softcap=50.0)
        # The sinks are the merge's alone: a split takes the keys, its merge folds the sinks after them.
        po, plse = composites.attention_decode_split_kv(q4i, cache, lens, scale=0.125, splits=2, softcap=50.0)
        om, lsem = composites.attention_decode_merge(po, plse, out_dtype=jnp.bfloat16, sinks=snk)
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


def test_a_quantized_decode_reads_both_cache_scales_before_its_sink():
    def decode(q, keys, values, k_scale, v_scale, lengths, pages, sinks, *, split=False, band=None):
        if band is None:
            cache = composites.DecodeCache(keys, values, table=pages, scales=(k_scale, v_scale))
            bias = None
        else:
            cache = composites.DecodeCache(keys, table=pages, scales=(k_scale,), value_dim=q.shape[-1])
            bias = composites.Bias("band", (band,), jnp.zeros(q.shape[:2], jnp.int32))
        if split:
            return composites.attention_decode_split(q, cache, lengths, scale=128 ** -0.5, sinks=sinks,
                                                     splits=2, bias=bias)
        return composites.attention_decode_direct(q, cache, lengths, scale=128 ** -0.5, sinks=sinks,
                                                  bias=bias)[0]

    shape = jax.ShapeDtypeStruct
    pool, scale = shape((4, 2, 16, 128), jnp.int8), shape((4, 2, 16), jnp.float32)
    args = (shape((1, 1, 16, 128), jnp.bfloat16), pool, pool, scale, scale,
            shape((1,), jnp.int32), shape((1, 2), jnp.int32), shape((16,), jnp.float32))
    assert composites.declined("sm_90a", decode, *args) is None
    # One live value at 1/2 competes with a zero sink at equal logits.
    values = [jnp.full(x.shape, v, x.dtype)
              for x, v in zip(args, (0, 1, 1, 1, 0.5, 1, 1, 0), strict=True)]
    sinks = values.pop()
    for split in (False, True):
        step = functools.partial(decode, *values, split=split)
        out, tangent = jax.jvp(step, (sinks,), (jnp.ones_like(sinks),))
        np.testing.assert_array_equal(out, jnp.full_like(out, 0.25), strict=True)
        np.testing.assert_array_equal(tangent, jnp.full_like(out, -0.125), strict=True)
        # The keys double as values. The band's log(3) against the zero sink gives the key 3/4 mass.
        band = jnp.full((1, 16, 1, 32), jnp.log(3.), jnp.float32)
        scored = functools.partial(step, band=band)
        out, tangent = jax.jvp(scored, (sinks,), (jnp.ones_like(sinks),))
        np.testing.assert_array_equal(out, jnp.full_like(out, 0.75), strict=True)
        np.testing.assert_array_equal(tangent, jnp.full_like(out, -0.1875), strict=True)


def _check_recurrence_and_extended_composites(rng: np.random.Generator) -> None:
    xc = jnp.asarray(rng.standard_normal((2, 16, 32)), jnp.bfloat16)
    wc = jnp.asarray(rng.standard_normal((32, 4)), jnp.float32)
    bc = jnp.asarray(rng.standard_normal((32,)), jnp.float32)

    def run_conv(xci, wci, bci):
        yc = composites.depthwise_conv1d_fwd(xci, wci, bias=bci, has_silu=True)
        dxc, dwc, dbc = composites.depthwise_conv1d_bwd(xci, wci, yc, bias=bci, has_silu=True)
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
        opm, lpm = composites.attention_decode_direct(
            qp, composites.DecodeCache(kpm, vpm, table=pti, head_major=False), lni, scale=0.125)
        ohm, lhm = composites.attention_decode_direct(
            qp, composites.DecodeCache(khm, vhm, table=pti), lni, scale=0.125)
        l_oob, *_ = composites.linear_ce_merge(mi, li, ti, ri, tgi, vocab_size=64, keep_oob_logsumexp=True)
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
    dw_tail = composites.grouped_tgmm(a_tail, b_tail, jnp.asarray([0, 3, 3, 6], jnp.int32))
    assert_rows_near(np.asarray(dw_tail[0]), np.full((4, 4), 3.0), "grouped_tgmm_group0", scaled=1e-5)
    np.testing.assert_array_equal(np.asarray(dw_tail[1]), np.zeros((4, 4), np.float32))
    assert_rows_near(np.asarray(dw_tail[2]), np.full((4, 4), 3.0), "grouped_tgmm_group2", scaled=1e-5)
    dw_zero = composites.grouped_tgmm(a_tail, b_tail, jnp.asarray([0, 0, 0, 0], jnp.int32))
    np.testing.assert_array_equal(np.asarray(dw_zero), np.zeros((3, 4, 4), np.float32))
    loss_cancel, *_ = composites.linear_ce_merge(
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
    _, inf_scales = composites.block_quantize(jnp.full((1, 32), jnp.inf, jnp.float32), format="mxfp8")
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
    y_inj, st_inj, _ = composites.row_norm_fwd(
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

    # 3. `gather_row(kind="gather_sum")` starts FP32 sum at `initial` and adds routes in order.
    r_ord = jnp.asarray([[1.0, 1.0], [-1.0, -1.0]], jnp.float32)
    t_ord = jnp.asarray([[0, 1]], jnp.int32)
    i_ord = jnp.full((1, 2), np.float32(2.0 ** -25), jnp.float32)
    got_ord = composites.gather_row(r_ord, t_ord, kind="gather_sum", initial=i_ord)
    np.testing.assert_array_equal(np.asarray(got_ord), np.zeros((1, 2), np.float32))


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
        y_bl = norm_swiglu.memory_blend(lni, mxi, rti, xi, lambda lane, m, r, t: lane)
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
        mixed = norm_swiglu.blend_kernel("auto", lanes, mix, rate, x.astype(jnp.float32))
        assert mixed == "rime", mixed
        with generation.chosen(routed_sum="rime"):
            assert routed.routed_kernel(x, tbl, initial=jnp.zeros((4, 64), jnp.float32)) == "xla"
    _check_seam_numerical_parity(rng, x, g, w)


def test_a_gemm_stores_a_float8_output_under_rimes_own_tag():
    """A bf16 GEMM whose output is float8_e4m3fn states it by Rime's wire tag (`SCHEMA["dtype_tags"]`'s
    `f8e4m3fn`), so it emits, and its output is the exact product of small integers rounded once to e4m3."""
    rng = np.random.default_rng(20818)
    a, b = (jnp.asarray(rng.integers(-3, 4, (16, 32)), jnp.bfloat16) for _ in range(2))
    out = jax.jit(lambda a, b: composites.gemm(a, b, output_dtype=jnp.float8_e4m3fn))(a, b)
    want = (a.astype(jnp.float32) @ b.astype(jnp.float32).T).astype(jnp.float8_e4m3fn)
    np.testing.assert_array_equal(out, want, strict=True)


def test_a_scan_of_threads_unstated_or_zero_takes_rimes_default_tile():
    """`threads_per_block=0`, as Rime's plan reads it, is Rime's default count, as an unstated one is: the
    scan tiles alike either way (`chunked_prefix_scan`)."""
    x = jnp.asarray(np.random.default_rng(20819).integers(-3, 4, (2, 3000)), jnp.float32)
    np.testing.assert_array_equal(composites.chunked_prefix_scan(x, threads_per_block=0),
                                  composites.chunked_prefix_scan(x), strict=True)


def test_rimes_gemms_keep_their_composites_under_checkify():
    """Every server step runs under `checkify`, which replaces a composite by its decomposition where that
    holds a scan, cond, call or derivative rule: Rime's GEMMs, whose meanings hold none, keep their
    composites there, so a routed product never runs as its portable math."""
    from jax.experimental import checkify

    rows = jnp.zeros((12, 16), jnp.bfloat16)
    matrices = jnp.zeros((2, 8, 16), jnp.bfloat16)
    offsets = jnp.asarray([0, 5, 12], jnp.int32)

    def products(rows, matrices, offsets):
        dense = composites.gemm(rows, matrices[0], output_dtype=jnp.float32)
        grouped = composites.grouped_gmm(rows, matrices, offsets, output_dtype=jnp.float32)
        gradient = composites.grouped_tgmm(rows, grouped[:, :8].astype(jnp.bfloat16), offsets)
        decode = composites.splitk_gemv(rows[:2], matrices[0])
        return dense, grouped, gradient, decode

    lowered = jax.jit(checkify.checkify(products)).lower(rows, matrices, offsets)
    emitted = sorted(call.name for call in kernel_calls(lowered) if call.kind == "rime")
    assert emitted == ["gemm", "grouped_gmm", "grouped_tgmm", "splitk_gemv"], emitted


def test_a_grouped_gemm_reads_its_matrices_where_they_lie_either_way():
    """`rime.grouped_gmm`'s meaning multiplies each group's rows by its matrix lying `[K, N]`
    (`b_layout='kn'`) or `[N, K]` alike, as `gemm.gemm` hands a forward's matrices (`[G, K, N]`)."""
    rng = np.random.default_rng(19777)
    rows = jnp.asarray(rng.integers(-3, 4, (12, 16)), jnp.bfloat16)
    matrices = jnp.asarray(rng.integers(-3, 4, (2, 16, 8)), jnp.bfloat16)
    offsets = jnp.asarray([0, 5, 12], jnp.int32)
    want = np.concatenate([np.asarray(rows[:5], np.float64) @ np.asarray(matrices[0], np.float64),
                           np.asarray(rows[5:], np.float64) @ np.asarray(matrices[1], np.float64)])
    laid_kn = composites.grouped_gmm(rows, matrices, offsets, b_layout="kn", output_dtype=jnp.float32)
    laid_nk = composites.grouped_gmm(rows, jnp.swapaxes(matrices, 1, 2), offsets, output_dtype=jnp.float32)
    np.testing.assert_array_equal(np.asarray(laid_kn, np.float64), want)
    np.testing.assert_array_equal(np.asarray(laid_nk, np.float64), want)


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
        return composites.gemm(x, w, inv_rms, weight, prologue_a=program, output_dtype=jnp.float32)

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
def test_a_projection_reads_an_rms_seams_blocks_through_its_public_prologue_on_rimes_gemm():
    """Row 19640 through `gemm.gemm`'s own prologue: the projection after a hyper-connection seam names each
    stream's inverse RMS on its rows and blocks of the depth (`axes.depth_blocks`, a `[rows, streams]` side,
    one value a block) and the norm's weight on its depth, its hook taking each tile as a launch hands it (its
    dimensions of one given back, `Hooks.before`). Rime's GEMM takes it (a B300 compile-only), and
    interpreted, its value and every operand's gradient are the float64 program's, each block's value read
    over its depths."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.axes import depth_blocks
    from dew.nn.kernels.hooks import Hook, Side

    rows, streams, span, width = 64, 4, 128, 128
    depth = streams * span

    def project(x, inv_rms, weight, w):
        prologue = Hook(lambda tile, inv, scale: tile * inv * scale,
                        (Side(inv_rms, ("rows", depth_blocks(span))), Side(weight, (None, "depth"))))
        return gemm.gemm(x, w, None, transpose_rhs=True, prologue=prologue, out_dtype=jnp.float32,
                         precision=jax.lax.Precision.DEFAULT, interpret_on_cpu=True)

    def step(x, inv_rms, weight, w, cotangent):
        out, pull = jax.vjp(project, x, inv_rms, weight, w)
        return out, *pull(cotangent)

    specs = tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in (
        ((rows, depth), jnp.bfloat16), ((rows, streams), jnp.float32), ((1, depth), jnp.float32),
        ((width, depth), jnp.bfloat16), ((rows, width), jnp.float32)))
    with generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]):
        lowered = jax.jit(project).lower(*specs[:4])
    assert [call.name for call in kernel_calls(lowered) if call.kind == "rime"] == ["gemm"]

    rng = np.random.default_rng(19640)
    x = jnp.asarray(rng.standard_normal((rows, depth)), jnp.bfloat16)
    inv_rms = jnp.asarray(0.5 + rng.random((rows, streams)), jnp.float32)
    weight = jnp.asarray(0.75 + rng.random((1, depth)) * 0.5, jnp.float32)
    w = jnp.asarray(rng.standard_normal((width, depth)) * 0.1, jnp.bfloat16)
    cotangent = jnp.asarray(rng.standard_normal((rows, width)), jnp.float32)
    with generation.assumed("sm103"):
        got = jax.jit(step)(x, inv_rms, weight, w, cotangent)

    reference = functools.partial(_seam_reference, span=span)

    want = (reference(x, inv_rms, weight, w), *jax.vjp(reference, x, inv_rms, weight, w)[1](cotangent))
    for label, value, held in zip(("value", "dx", "dinv_rms", "dweight", "dw"), got, want, strict=True):
        assert_rows_near(np.asarray(value, np.float64).reshape(value.shape[0], -1),
                         np.asarray(held, np.float64).reshape(held.shape[0], -1), f"rms seam {label}",
                         scaled=2e-2)


@COMPILES_ON_CPU
def test_an_epilogue_reading_a_vector_of_its_rows_traces_it_at_its_own_rank_on_rimes_gemm():
    """An epilogue whose side is one value a row (`('rows',)`, a vector), its hook broadcasting it across the
    columns itself (`broadcast_to(scale[:, None], acc.shape)`): Rime's element program traces the side at the
    rank a launch hands it (`Hooks.side_tiles`), so Rime's GEMM takes the product (a B300 compile-only), and
    interpreted its value is the program's, each row scaled by its own value."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.hooks import Hook, Side

    rows, depth, width = 128, 256, 64

    def project(x, scale, w):
        epilogue = Hook(lambda acc, scale: acc * jnp.broadcast_to(scale[:, None], acc.shape),
                        (Side(scale, ("rows",)),))
        return gemm.gemm(x, w, None, transpose_rhs=True, epilogue=epilogue, out_dtype=jnp.float32,
                         precision=jax.lax.Precision.DEFAULT, interpret_on_cpu=True)

    specs = tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in (
        ((rows, depth), jnp.bfloat16), ((rows,), jnp.float32), ((width, depth), jnp.bfloat16)))
    with generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]):
        lowered = jax.jit(project).lower(*specs)
    assert [call.name for call in kernel_calls(lowered) if call.kind == "rime"] == ["gemm"]

    rng = np.random.default_rng(19862)
    x = jnp.asarray(rng.standard_normal((rows, depth)), jnp.bfloat16)
    scale = jnp.asarray(0.5 + rng.random(rows), jnp.float32)
    w = jnp.asarray(rng.standard_normal((width, depth)) * 0.1, jnp.bfloat16)
    with generation.assumed("sm103"):
        got = jax.jit(project)(x, scale, w)
    want = (np.asarray(x, np.float64) @ np.asarray(w, np.float64).T) * np.asarray(scale, np.float64)[:, None]
    assert_rows_near(np.asarray(got, np.float64), want, "an epilogue's vector of its rows", scaled=1e-2)


def test_an_epilogue_reads_only_live_entries_and_rounds_each_narrow_operation():
    """Combine a narrow intermediate, an unused side, row weights, column tables and scalar shifts."""
    from dew._rime import hooks

    def epilogue(acc, unread, bias, side, tables, weights, shifts):
        del unread
        rounded = side - jnp.square(acc.astype(jnp.bfloat16)).astype(jnp.float32) * 3.0
        for table, weight, shift in zip(tables, weights, shifts, strict=True):
            acc = acc + weight * table + shift
        return rounded, acc + bias, jnp.broadcast_to(bias, acc.shape)

    rows, cols, count = 64, 96, 3
    rng = np.random.default_rng(19967)
    acc = (1.0 + rng.random((2, rows, cols))).astype(np.float32)
    bias, side, tables, weights, shifts = (rng.standard_normal(shape).astype(np.float32) for shape in (
        (cols,), (rows, cols), (count, cols), (count, rows), (count,)))
    axes = ("rows", "columns")
    column = jax.ShapeDtypeStruct((hooks.TILE[1],), jnp.float32)
    weight_tile = jax.ShapeDtypeStruct((hooks.TILE[0], 1), jnp.float32)
    scalar = jax.ShapeDtypeStruct((), jnp.float32)
    tiles = [(column, ("columns",)), (column, ("columns",)),
             (jax.ShapeDtypeStruct(hooks.TILE, jnp.float32), axes), ((column,) * count, ("whole", "columns")),
             ((weight_tile,) * count, ("whole", "rows")), ((scalar,) * count, ("whole",))]
    program = hooks.program(epilogue, 1, tiles, axes, jnp.float32, (jnp.float32,) * 3)
    sides = program.operands(tuple(map(jnp.asarray, (bias * 0, bias, side, tables, weights, shifts))),
                             [placing for _, placing in tiles])
    assert len(sides) == 2 + 3 * count
    rounded, got, shared = hooks.apply(program.text, [jnp.asarray(acc)], sides,
                                       rows=jnp.arange(rows)[:, None], cols=jnp.arange(cols)[None, :])
    np.testing.assert_array_equal(shared, np.broadcast_to(bias, acc.shape), strict=True)
    narrow = acc.astype(jnp.bfloat16).astype(np.float32)
    square = (narrow * narrow).astype(jnp.bfloat16).astype(np.float32)
    np.testing.assert_array_equal(rounded, side - square * np.float32(3.0), strict=True)
    for table, weight, shift in zip(tables, weights, shifts, strict=True):
        acc = acc + weight[:, None] * table[None, :] + shift
    np.testing.assert_array_equal(got, acc + bias, strict=True)


def test_a_grouped_epilogue_scatters_records_and_their_partial_sums():
    """Scatter full rows and their partial sums in different layouts, including an incomplete last block."""
    import rime

    builder = rime.HookBuilder(1, [])
    field = builder.side("f32", group=False, row="*", col="@4.1.2")
    pair = builder.declare("f32", group=False, row="-", col="+*/2")
    delta = builder.binary("sub", builder.entry(pair, 1), builder.entry(pair, 0))
    y = builder.binary("add", builder.binary("mul", builder.lane(0), field), delta)
    builder.output(y, "f32")
    builder.output_summed(y, 4)
    values = jnp.arange(30, dtype=jnp.float32).reshape(3, 10)
    records = jnp.arange(18, dtype=jnp.float32).reshape(3, 3, 2)
    parts = jnp.arange(20, dtype=jnp.float32)
    bank = jnp.broadcast_to(jnp.eye(10, dtype=values.dtype), (2, 10, 10))
    offsets = jnp.array([0, 1, 3], jnp.int32)
    made, sums = composites.grouped_gmm(values, bank, offsets, records, parts,
                                       hook=builder.finish(), scatter=jnp.array([2, 0, 1]))
    expected = (values * jnp.repeat(records[..., 1], 4, axis=1)[:, :10] + 10)[jnp.array([1, 2, 0])]
    np.testing.assert_array_equal(made, expected, strict=True)
    partials = jnp.stack([expected[:, i:i + 4].sum(-1) for i in range(0, 10, 4)])
    np.testing.assert_array_equal(sums, partials, strict=True)


@COMPILES_ON_CPU
def test_a_product_whose_rows_a_mesh_splits_alone_runs_each_devices_rows_on_rimes_gemm():
    """Rows an Explicit data axis splits over two B300s (compile-only), the matrix every device holds: each
    device's rows its own call on Rime's GEMM (`gemm_route.device_rows`), the step exchanging nothing,
    where the call split whole ran XLA's program (row 19864)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels import gemm, generation

    mesh = Mesh(generation.compile_only_gpus("sm103", 2), ("data",), axis_types=(AxisType.Explicit,))
    rows = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec("data")))
    matrix = jax.ShapeDtypeStruct((128, 256), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec()))

    def project(x, w):
        return gemm.gemm(x, w, None, transpose_rhs=True, out_dtype=jnp.bfloat16)

    with jax.set_mesh(mesh), generation.assumed("sm103"):
        lowered = jax.jit(project).lower(rows, matrix)
        (module,) = hlo.compiled_modules(lowered.compile())
    assert [call.name for call in kernel_calls(lowered) if call.kind == "rime"] == ["gemm"]
    collectives = ("all-gather", "all-reduce", "reduce-scatter", "all-to-all", "collective-permute")
    exchanges = [each.opcode for each in hlo.instructions(module) if each.opcode.startswith(collectives)]
    assert not exchanges, exchanges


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
        out, lse, tail = composites.attention_surface(q, k, v, **given)
        (delta,) = composites.attention_surface_delta(q, k, v, cotangent, out, lse, tail, **given)
        return out, *composites.attention_surface_backward(q, k, v, cotangent, lse, tail, delta, **given)

    pairs = 2.0 * batch * (length * (length + 1) // 2)
    forward = pairs * (head + head)
    counted(attended, operands, three, (3 * forward, 3 * forward + pairs * head, 0, 0))

    def sunk(q, k, v, cotangent, sinks):
        out, lse, tail = composites.attention_surface(q, k, v, sinks=sinks, **given)
        (delta,) = composites.attention_surface_delta(q, k, v, cotangent, out, lse, tail, products=True,
                                                      **given)
        return out, *composites.attention_surface_backward(q, k, v, cotangent, lse, tail, delta, **given)

    counted(sunk, [*operands, ((1,), jnp.float32)], three, (3 * forward, 4 * forward + pairs * head, 0, 0))

    reads = 32

    def selected(q, k, v, cotangent, start, end, *, fill=None):
        bounds = dict(given, spans=composites.Spans(start, end), reads=reads, reached=(reads - 1, 0),
                      fill=fill)
        out, lse, tail = composites.attention_surface(q, k, v, **bounds)
        (delta,) = composites.attention_surface_delta(q, k, v, cotangent, out, lse, tail,
                                                      products=fill is not None, **bounds)
        return out, *composites.attention_surface_backward(q, k, v, cotangent, lse, tail, delta, **bounds)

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
    counted(lambda a, b, offsets: composites.grouped_tgmm(a, b, offsets),
            (((tokens, depth), jnp.bfloat16), ((tokens, columns), jnp.bfloat16), ((groups + 1,), jnp.int32)),
            lambda launched: launched == ["grouped_tgmm"], (product, product, 0, product))


@COMPILES_ON_CPU
def test_a_grouped_epilogue_holds_its_zero_sums_value_on_rows_past_traced_groups_on_rimes_gemm():
    """A grouped product through an epilogue whose group sizes are traced (a capacity's routing, its last rows
    no group's): Rime's grouped GEMM takes it (a B300 compile-only), and run on the host (its composites'
    decompositions) every row past the groups holds the epilogue of a zero sum at the last group's place, as
    XLA's program of the call does, where Rime's kernel writes zeros there (row 19865)."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.hooks import Hook, Side

    rows, depth, width = 96, 128, 64

    def product(x, bank, sizes, bias):
        epilogue = Hook(lambda acc, bias: acc + 1.0 + bias, (Side(bias, ("groups", "columns")),))
        return gemm.gemm(x, bank, sizes, out_dtype=jnp.float32, epilogue=epilogue,
                         precision=jax.lax.Precision.DEFAULT, interpret_on_cpu=True)

    specs = tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in (
        ((rows, depth), jnp.bfloat16), ((2, depth, width), jnp.bfloat16), ((2,), jnp.int32),
        ((2, width), jnp.float32)))
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(grouped_matmul="rime")):
        lowered = jax.jit(product).lower(*specs)
    assert [call.name for call in kernel_calls(lowered) if call.kind == "rime"] == ["grouped_gmm"]

    rng = np.random.default_rng(19865)
    x = jnp.asarray(rng.standard_normal((rows, depth)) / 8, jnp.bfloat16)
    bank = jnp.asarray(rng.standard_normal((2, depth, width)) / 8, jnp.bfloat16)
    sizes = jnp.asarray([40, 30], jnp.int32)
    bias = jnp.asarray(rng.standard_normal((2, width)), jnp.float32)
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"):
        got = np.asarray(jax.jit(product)(x, bank, sizes, bias), np.float64)
    groups = np.repeat([0, 1, 1], [40, 30, rows - 70])
    sums = np.einsum("rd,rdw->rw", np.asarray(x, np.float64), np.asarray(bank, np.float64)[groups])
    sums[70:] = 0.0
    want = sums + 1.0 + np.asarray(bias, np.float64)[groups]
    assert_rows_near(got, want, "a grouped epilogue past its traced groups", scaled=1e-2)


@COMPILES_ON_CPU
def test_a_named_fused_epilogue_runs_inside_rimes_gemm():
    """A product whose epilogue the call names fused (`gemm_epilogue="fused"`, the stage its launch must run)
    on Rime's GEMMs named too: Rime's GEMM runs the epilogue in its launch, carrying its typed epilogue
    program inside the composite with no trailing multiply outside, and computes the doubled product."""
    from jax.extend.mlir import ir

    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.hooks import Hook
    from dew.nn.kernels.lowered import operations, reached_operations, rime_launch

    def project(x, w):
        return gemm.gemm(x, w, None, transpose_rhs=True, out_dtype=jnp.bfloat16,
                         epilogue=Hook(lambda acc: acc * 2.0), stages=(generation.Choice.GEMM_EPILOGUE,))

    specs = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((128, 512), jnp.bfloat16))
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(grouped_matmul="rime", gemm_epilogue="fused")):
        lowered = jax.jit(project).lower(*specs)
    assert [call.name for call in kernel_calls(lowered) if call.kind == "rime"] == ["gemm"]

    def epilogue_attr(operation):
        if rime_launch(operation) != "rime.gemm":
            return None
        stated = ir.DictAttr(operation.attributes["composite_attributes"])
        attrs = {stated[at].name: stated[at].attr for at in range(len(stated))}
        return str(attrs["hook"]) if "hook" in attrs else ""

    programs = reached_operations(lowered, epilogue_attr)
    assert len(programs) == 1 and programs[0], programs
    assert "stablehlo.multiply" not in operations(lowered)

    rng = np.random.default_rng(19866)
    x = jnp.asarray(rng.standard_normal((32, 64)) / 4, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((48, 64)) / 4, jnp.bfloat16)
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="rime", gemm_epilogue="fused"):
        got = np.asarray(jax.jit(project)(x, w), np.float64)
    want = (np.asarray(x, np.float64) @ np.asarray(w, np.float64).T) * 2.0
    assert_rows_near(got, want, "named fused epilogue doubled product", scaled=2e-2)


@COMPILES_ON_CPU
def test_mxfp8_dense_gemm_with_e8m0_scales_emits_native_rime_binary():
    """Dense MXFP8 `rime.gemm` with `float8_e8m0fnu` scales runs portable fallback everywhere and
    compiles to a zero-spill native Rime cubin on compile-only sm100 when Rime composites are supported."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import assembled

    def dense_mx(a_c, b_c, a_s, b_s):
        return composites.gemm(a_c, b_c, a_s, b_s, scale_mode="mxfp8", output_dtype=jnp.bfloat16)

    rng = np.random.default_rng(19447)
    a_c = jnp.asarray(rng.standard_normal((32, 64)) * 0.5, jnp.float8_e4m3fn)
    b_c = jnp.asarray(rng.standard_normal((32, 64)) * 0.5, jnp.float8_e4m3fn)
    a_s_f32 = (2.0 ** rng.integers(-3, 4, size=(32, 2))).astype(np.float32)
    b_s_f32 = (2.0 ** rng.integers(-3, 4, size=(32, 2))).astype(np.float32)
    a_s = jnp.asarray(a_s_f32, jnp.float8_e8m0fnu)
    b_s = jnp.asarray(b_s_f32, jnp.float8_e8m0fnu)
    got = jax.jit(dense_mx)(a_c, b_c, a_s, b_s)
    a_dec = (a_c.astype(jnp.float32).reshape(32, 2, 32) * jnp.asarray(a_s_f32)[:, :, None]).reshape(32, 64)
    b_dec = (b_c.astype(jnp.float32).reshape(32, 2, 32) * jnp.asarray(b_s_f32)[:, :, None]).reshape(32, 64)
    want = (a_dec @ b_dec.T).astype(jnp.bfloat16)
    assert_rows_near(np.asarray(got, np.float32), np.asarray(want, np.float32), "mxfp8_portable", scaled=2e-2)

    specs = (
        jax.ShapeDtypeStruct((256, 256), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((256, 256), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((256, 8), jnp.float8_e8m0fnu),
        jax.ShapeDtypeStruct((256, 8), jnp.float8_e8m0fnu),
    )
    compiled = lowered_for(dense_mx, specs, "sm100").compile()
    binaries = [b for b in assembled.binaries(compiled) if b.kind == "rime" and "gemm" in b.kernel]
    assert binaries and all(b.frame == 0 for b in binaries), assembled.binaries(compiled)


def test_rime_composites_survive_checkify_and_round_pre_act():
    """`checkify.user_checks` preserves `rime.*` composites, and `round_pre_act` rounds gate/up."""
    from jax.experimental import checkify

    rng = np.random.default_rng(19303)
    x = jnp.asarray(rng.standard_normal((8, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (64,)), jnp.bfloat16)
    logits = jnp.asarray(rng.standard_normal((4, 16)), jnp.float32)

    def checked_step(xi, wi, lgi):
        y_n, _ = composites.row_norm_fwd(xi, weight=wi, kind="rmsnorm", eps=1e-6)
        rw, ri, rs = router.routed(lgi, form=router.RouterForm(4))
        return y_n, rw, ri, rs

    checked_fn = checkify.checkify(checked_step, errors=checkify.user_checks)
    err, c_outs = _assert_emits_rime(
        checked_fn, x, w, logits, expected_names={"row_norm_fwd", "router"})
    err.throw()
    ref_outs = jax.jit(checked_step)(x, w, logits)
    for got, ref in zip(c_outs, ref_outs, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

    # `round_pre_act=True` rounds `(gate, up)` AND `act(gate)` to `output_dtype` before `* up`
    # (matching `activations.gated_product`: BF16 `gate=0.5, up=1.5 -> 0.46484375`, not `0.466796875`).
    a_r = jnp.zeros((16, 32), jnp.bfloat16).at[:, 0].set(1.0)
    b_r = jnp.zeros((16, 32), jnp.bfloat16).at[:8, 0].set(0.5).at[8:, 0].set(1.5)
    y_raw = composites.gemm(a_r, b_r, epilogue="swiglu_packed", output_dtype=jnp.bfloat16)
    y_rpa = composites.gemm(a_r, b_r, epilogue="swiglu_packed", output_dtype=jnp.bfloat16, round_pre_act=True)
    y_gmm = composites.grouped_gmm(
        a_r, b_r[None, :, :], jnp.asarray([0, 16], jnp.int32),
        epilogue="swiglu_packed", output_dtype=jnp.bfloat16, round_pre_act=True)
    y_gemv = composites.splitk_gemv(
        a_r[:1], b_r, epilogue="swiglu_packed", output_dtype=jnp.bfloat16, round_pre_act=True)
    assert float(y_rpa[0, 0]) == 0.46484375
    assert float(y_gmm[0, 0]) == 0.46484375
    assert float(y_gemv[0, 0]) == 0.46484375
    assert float(y_raw[0, 0]) == 0.466796875
    # `b_layout="kn"` reads `[K, N]` / `[G, K, N]` identically to transposed K-minor `"nk"`.
    y_kn = composites.gemm(
        a_r, b_r.T, epilogue="swiglu_packed", output_dtype=jnp.bfloat16, round_pre_act=True, b_layout="kn")
    y_gkn = composites.grouped_gmm(
        a_r, b_r.T[None, :, :], jnp.asarray([0, 16], jnp.int32),
        epilogue="swiglu_packed", output_dtype=jnp.bfloat16, round_pre_act=True, b_layout="kn")
    np.testing.assert_array_equal(np.asarray(y_kn), np.asarray(y_rpa))
    np.testing.assert_array_equal(np.asarray(y_gkn), np.asarray(y_gmm))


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
            lambda xl, ol, a, b_, c, d, wl: composites.gemm(
                jax.lax.ragged_all_to_all(xl, ol, a, b_, c, d, axis_name="fsdp"),
                wl, b_layout="kn", output_dtype="bf16", explicit=True),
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
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
    from dew.training.ahead import compile_ahead

    mesh = MeshSpec(stage=2).build(generation.compile_only_gpus("sm103", 2, 2**36))
    model = models.build(
        "causal_transformer", vocab_size=96,
        **{**TINY_DECODER, "emb_features": 64, "num_layers": 4, "dtype": "bfloat16"}, num_kv_heads=2)
    batch = token_rows(96, 8, 17)
    for scan_mode in ("plain", "scanned"):
        trainer = Trainer(
            LMObjective(model, 16), optax.adam(1e-3), key=jax.random.key(0), mesh=mesh,
            advanced=TrainerAdvanced(layout=Layout(min_shard=256)), microbatches=2)
        with generation.routes() as routes, generation.chosen(layer_scan=scan_mode):
            ahead = compile_ahead(trainer, batch)
        assert ahead.starts, scan_mode
        selected = {(route.choice, route.kernel) for route in routes}
        assert ("gated_mlp", "fused") in selected and ("grouped_matmul", "rime") in selected, (
            scan_mode, selected)
        for spec in (MeshSpec(), MeshSpec(stage=2)):
            with generation.chosen(layer_scan=scan_mode):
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


def _named_step(rows: int, depth: int, width: int, *, transposed: bool = True):
    """A bf16 product's step whose matrix lies depth-contiguous (`gemm`'s `transpose_rhs`: `[width, depth]`
    read as `[depth, width]`), or where not `transposed` as a layer stores it, its value and pullback, and
    its operands' shapes."""
    from dew.nn.kernels import gemm

    def step(x, w, cotangent):
        out, pull = jax.vjp(lambda x, w: gemm.gemm(x, w, None, transpose_rhs=transposed,
                                                   out_dtype=jnp.bfloat16), x, w)
        return out, pull(cotangent)

    return step, [jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in (
        (rows, depth), (width, depth) if transposed else (depth, width), (rows, width))]


@pytest.mark.parametrize(("rows", "width", "depth", "deterministic"), [
    (1, 2080, 1024, False), (4, 2080, 1024, False), (64, 2080, 1024, False),
    (64, 1024, 16384, False), (64, 1024, 16384, True),
])
def test_a_draws_rows_by_a_depth_contiguous_matrix_take_rimes_gemv_or_gemm(
        request, rows, width, depth, deterministic):
    """A draw's product named on Rime runs in one GEMM. A deep projection's sums its depth in one part, or in
    several where an atomic sum is allowed, or takes a split GEMV and its fixed-order merge, whichever Rime's
    quotes price lower. Check Rime's admission, storage and product together.
    """
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn import moe
    from dew.nn.kernels import assembled, gemm, generation

    request.getfixturevalue("with_deterministic_ops" if deterministic else "without_deterministic_ops")

    def step(x, matrix):
        return gemm.gemm(x, matrix, None, transpose_rhs=True, out_dtype=jnp.bfloat16)

    mesh = Mesh(np.array(generation.compile_only_gpus("sm103")), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())
    specs = (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16, sharding=on_gpu),
             jax.ShapeDtypeStruct((width, depth), jnp.bfloat16, sharding=on_gpu))
    with (compiling_for("sm103", mesh), moe.inference_exchanges(), generation.chosen(grouped_matmul="rime"),
          generation.routes() as routes):
        lowered = jax.jit(step).lower(*specs)
        compiled = lowered.compile()
    assert ("grouped_matmul", "rime") in {(route.choice.value, route.kernel) for route in routes}
    # The product the selector picked reaches a Rime launch, GEMM or GEMV, and its compiled binaries.
    assert any(call.kind == "rime" for call in kernel_calls(lowered)), kernel_calls(lowered)
    assert any(binary.kind == "rime" for binary in assembled.binaries(compiled)), assembled.binaries(compiled)
    # A matrix-sized array the step writes is the matrix copied: padded, transposed or merged.
    (module,) = hlo.compiled_modules(compiled)
    written = [each.name for each in hlo.instructions(module)
               if each.opcode in ("fusion", "copy", "transpose")
               and math.prod(each.proto.shape.dimensions) >= depth * width]
    assert not written, written

    rng = np.random.default_rng(19102)
    # Whole numbers, whose fp32 sums are exact in any order.
    x, matrix = (jnp.asarray(rng.integers(-2, 3, spec.shape), jnp.bfloat16) for spec in specs)
    with (generation.assumed("sm103", interpreted=True), moe.inference_exchanges()):
        got = jax.jit(step)(x, matrix)
    want = jnp.dot(x, matrix.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))


@COMPILES_ON_CPU
@pytest.mark.parametrize("transposed", [False, True], ids=["as-stored", "depth-contiguous"])
def test_a_product_named_on_rimes_gemms_runs_its_derivatives_on_rimes_gemms_too(transposed):
    """A bf16 product named on Rime's GEMMs (`Kernels(grouped_matmul="rime")`, a B300 compile-only), its
    matrix as a layer stores it, which a server's dense products read, or lying depth-contiguous: its forward,
    its input gradient, which reads the matrix the other way (`rime.gemm`'s `b_layout`), and its kernel
    gradient (`rime.grouped_tgmm`'s one group) are each Rime's, as its planner takes them, each composite the
    step emits compiled to Rime's kernel and each GEMM handed the matrix as it lies."""
    from dew.nn.kernels import assembled, generation

    step, specs = _named_step(384, 512, 768, transposed=transposed)
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(grouped_matmul="rime"), generation.routes() as routes):
        lowered = jax.jit(step).lower(*specs)
    taken = collections.Counter((route.kernel, None if route.refusal is None else route.refusal.code)
                                for route in routes if route.choice is generation.Choice.GROUPED_MATMUL)
    # The forward and both derivative products on Rime, in whatever order they trace.
    assert taken == {("rime", None): 3}, taken
    emitted = sorted(call.name for call in kernel_calls(lowered) if call.kind == "rime")
    natives = [binary for binary in assembled.binaries(lowered.compile()) if binary.kind == "rime"]
    # Narrow bf16 dense GEMMs on sm103 split K through FP32 sums + finish (`rime_gemm_s4_finish_`).
    products = [binary for binary in natives if "_finish_" not in binary.kernel]
    assert (emitted == ["gemm", "gemm", "grouped_tgmm"] and len(products) == 3
            and all(binary.kernel.startswith(("rime_gemm_", "rime_tgmm_")) for binary in natives)), (
        emitted, natives)
    read = [call for call in kernel_calls(lowered) if call.name == "gemm"]
    assert all(specs[1].shape in {shape for shape, _ in call.signature[0]} for call in read), read

    # Rows 19502, 19504: under `vmap`, each lane's rows folded over the one matrix (a dense product, the input
    # gradient handed to the ordinary products through the fold's redispatch, `GroupedCase.derived`) and each
    # lane's own matrix folded into a grouped product whose host-known groups hold every row
    # (`_routes_every_row`): each fold's products Rime's GEMMs, apart.
    lanes = [jax.ShapeDtypeStruct((2, *each.shape), each.dtype) for each in specs]
    for in_axes, operands in (((0, None, 0), (lanes[0], specs[1], lanes[2])), (0, tuple(lanes))):
        with (generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"),
              generation.routes() as routes):
            jax.jit(jax.vmap(step, in_axes=in_axes)).trace(*operands).lower()
        taken = {(route.choice.value, route.kernel) for route in routes}
        assert ("grouped_matmul", "rime") in taken, (in_axes, taken)


@COMPILES_ON_CPU
def test_a_dense_layer_named_on_rimes_gemms_plans_its_product_on_abstract_operands():
    """A plain Dense layer's product named on Rime's GEMMs (`Kernels(grouped_matmul="rime")`, a B300
    compile-only): its projection asks the route of its rows' and kernel's shapes alone
    (`projections.launches`), which Rime's planner judges abstractly, and the step emits Rime's gemm."""
    from dew.nn.dense import Dense
    from dew.nn.kernels import generation

    layer = Dense(768, use_bias=False, dtype=jnp.bfloat16)

    def step(x, kernel):
        return layer.apply({"params": {"kernel": kernel}}, x)

    specs = (jax.ShapeDtypeStruct((384, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 768), jnp.bfloat16))
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(grouped_matmul="rime")):
        lowered = jax.jit(step).lower(*specs)
    assert [call.name for call in kernel_calls(lowered) if call.kind == "rime"] == ["gemm"]


@COMPILES_ON_CPU
def test_a_kernel_gradient_stored_through_an_epilogue_never_runs_rimes_without_it():
    """A kernel gradient stored through a translatable entrywise epilogue (`gemm.gemm_t`'s `epilogue`, its
    sums rounded to bf16 in the launch, stored fp32) runs inside `rime.grouped_tgmm` with its hook, while an
    untranslatable whole-matrix epilogue is refused cleanly and never runs `rime.grouped_tgmm` without it."""
    from dew.nn.kernels import gemm, generation

    def gradient(x, cotangent):
        return gemm.gemm_t(x, cotangent, None, out_dtype=jnp.float32,
                           epilogue=lambda sums: sums.astype(jnp.bfloat16))

    def untranslatable_gradient(x, cotangent):
        return gemm.gemm_t(x, cotangent, None, out_dtype=jnp.float32,
                           epilogue=lambda sums: sums - jnp.mean(sums))

    specs = (jax.ShapeDtypeStruct((384, 512), jnp.bfloat16), jax.ShapeDtypeStruct((384, 768), jnp.bfloat16))
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(grouped_matmul="rime"), generation.routes() as routes):
        lowered = jax.jit(gradient).lower(*specs)
    emitted_rime = {call.name.split("__")[0] for call in kernel_calls(lowered) if call.kind == "rime"}
    assert "grouped_tgmm" in emitted_rime, emitted_rime
    products = [route for route in routes if route.choice is generation.Choice.GROUPED_MATMUL]
    assert products and any(route.kernel == "rime" for route in products), products

    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(grouped_matmul="rime"), generation.routes() as blocked_routes):
        blocked = jax.jit(untranslatable_gradient).lower(*specs)
    assert not [call.name for call in kernel_calls(blocked) if call.kind == "rime"]
    blocked_products = [route for route in blocked_routes if route.choice is generation.Choice.GROUPED_MATMUL]
    assert blocked_products and all(route.kernel != "rime" for route in blocked_products), blocked_products

    rng = np.random.default_rng(19818)
    x, cotangent = (jnp.asarray(rng.standard_normal(spec.shape) / 8, jnp.bfloat16) for spec in specs)
    got = np.asarray(jax.jit(gradient)(x, cotangent)[0], np.float32)
    want = np.asarray(jnp.asarray(np.asarray(x, np.float64).T @ np.asarray(cotangent, np.float64),
                                  jnp.bfloat16), np.float32)
    assert_rows_near(got, want, "kernel gradient's rounding epilogue", scaled=1e-2)


@COMPILES_ON_CPU
def test_a_narrow_kernel_gradient_in_parts_takes_its_fp32_sums_and_rounds_them_once():
    """A bf16 kernel gradient of few output tiles (`gemm.gemm_t`: two groups of 512 rows, 128 by 64 features),
    named on Rime's GEMMs (a B300 compile-only): Rime's plan of its FP32 sums splits their rows into parts
    (`composites.tgmm_parts`), which Rime adds up in FP32 alone, so its `rime.grouped_tgmm` returns them FP32,
    rounded to bf16 once after, and its value is the product's of each group's rows rounded once."""
    from dew._rime import composites
    from dew.nn.kernels import gemm, generation

    sizes = np.asarray([200, 312], np.int32)

    def gradient(x, cotangent):
        return gemm.gemm_t(x, cotangent, jnp.asarray(sizes), out_dtype=jnp.bfloat16)

    specs = (jax.ShapeDtypeStruct((512, 128), jnp.bfloat16), jax.ShapeDtypeStruct((512, 64), jnp.bfloat16))
    assert composites.tgmm_parts("sm_103a", *specs, len(sizes), gather_mode="none") > 1
    named = (generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"))
    with named[0], jax.default_device(generation.compile_only_gpus("sm103")[0]), named[1]:
        lowered = jax.jit(gradient).lower(*specs)
    made = [element for call in kernel_calls(lowered) if call.name.split("__")[0] == "grouped_tgmm"
            for _, element in call.signature[1]]
    assert made == ["f32"], kernel_calls(lowered)

    rng = np.random.default_rng(20063)
    x, cotangent = (jnp.asarray(rng.standard_normal(spec.shape) / 8, jnp.bfloat16) for spec in specs)
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"):
        got = np.asarray(jax.jit(gradient)(x, cotangent), np.float32)
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    wide = (np.asarray(x, np.float64), np.asarray(cotangent, np.float64))
    want = np.stack([np.asarray(jnp.asarray(wide[0][lo:hi].T @ wide[1][lo:hi], jnp.bfloat16), np.float32)
                     for lo, hi in itertools.pairwise(bounds)])
    assert_rows_near(got.reshape(-1, got.shape[-1]), want.reshape(-1, want.shape[-1]),
                     "a narrow kernel gradient's parts", scaled=1e-2)


@COMPILES_ON_CPU
def test_a_combined_grouped_products_reverse_reads_its_slots_tokens_on_rimes_gemms():
    """A grouped product whose rows a mixture's combine weighs and sums into their tokens
    (`combined.Combined`, an expert MLP's down projection), named on Rime's GEMMs: its reverse reads each
    slot's token's cotangent through the sorted slots (`Combined.rows`, a `Gather` whose entries are slots,
    its rows their quotients by the top-k), in its input gradient's product and its kernel gradient's steps
    alike. Both are Rime's (a B300 compile-only), and run on the host (its composites' decompositions), the
    value and both gradients are the float64 program's, each slot reading its own token's row."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.combined import Combined

    tokens, top_k, depth, width = 48, 2, 128, 64
    rng = np.random.default_rng(19837)
    order = rng.permutation(tokens * top_k).astype(np.int32)
    table = np.argsort(order).astype(np.int32).reshape(tokens, top_k)
    sizes = np.asarray([40, 56], np.int32)

    def combined(rows, matrices, weights):
        scales = jax.lax.stop_gradient(weights.ravel()[order])
        return gemm.gemm(rows, matrices, jnp.asarray(sizes), out_dtype=jnp.bfloat16, interpret_on_cpu=True,
                         scatter=Combined(jnp.asarray(order), jnp.asarray(table), weights, scales))

    def step(rows, matrices, weights, cotangent):
        out, pull = jax.vjp(combined, rows, matrices, weights)
        return out, *pull(cotangent)[:2]

    specs = (jax.ShapeDtypeStruct((tokens * top_k, depth), jnp.bfloat16),
             jax.ShapeDtypeStruct((2, depth, width), jnp.bfloat16),
             jax.ShapeDtypeStruct((tokens, top_k), jnp.float32),
             jax.ShapeDtypeStruct((tokens, width), jnp.bfloat16))
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(grouped_matmul="rime")):
        lowered = jax.jit(step).lower(*specs)
    emitted = {call.name for call in kernel_calls(lowered) if call.kind == "rime"}
    assert {"grouped_gmm", "grouped_tgmm"} <= emitted, emitted

    rows, matrices = (jnp.asarray(rng.standard_normal(spec.shape) / 8, jnp.bfloat16) for spec in specs[:2])
    weights, cotangent = (jnp.asarray(rng.random(spec.shape), spec.dtype) for spec in specs[2:])
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"):
        got = jax.jit(step)(rows, matrices, weights, cotangent)

    groups = np.repeat(np.arange(2), sizes)
    wide_rows, wide_matrices = np.asarray(rows, np.float64), np.asarray(matrices, np.float64)
    wide_weights, wide_cotangent = np.asarray(weights, np.float64), np.asarray(cotangent, np.float64)
    products = np.einsum("rd,rdw->rw", wide_rows, wide_matrices[groups])
    want_out = np.einsum("tkw,tk->tw", products[table], wide_weights)
    # Each slot's cotangent its token's, weighed by its route's weight.
    slot_cotangent = np.zeros((tokens * top_k, width))
    slot_cotangent[table] = wide_cotangent[:, None, :] * wide_weights[..., None]
    want_rows = np.einsum("rw,rdw->rd", slot_cotangent, wide_matrices[groups])
    want_matrices = np.stack([wide_rows[groups == g].T @ slot_cotangent[groups == g] for g in range(2)])
    labels = ("value", "rows' gradient", "matrices' gradient")
    for label, value, want in zip(labels, got, (want_out, want_rows, want_matrices), strict=True):
        assert_rows_near(value, want, f"a combined grouped product's {label}", scaled=2e-2)


def test_a_rime_named_laid_products_fp32_cotangent_hands_its_bf16_parts_to_the_ordinary_products():
    """Row 19325: a laid bf16 product (`transpose_rhs`) storing fp32 under a bf16 sum (`summed_as`), its
    reverse asked at the highest precision: its input gradient's fp32 cotangent splits into bf16 parts
    (`gemm_route.TermPlan`), each part's probe and launch asked in the reverse pass's role
    (`GroupedCase.derived`), so a call naming Rime's GEMMs hands them to the ordinary products, where it
    refused them as a primal's of the other orientation."""
    from dew.nn.kernels import gemm, generation

    def step(x, w, cotangent):
        out, pull = jax.vjp(lambda x, w: gemm.gemm(x, w, None, transpose_rhs=True, out_dtype=jnp.float32,
                                                   summed_as=(jnp.bfloat16,),
                                                   precision=jax.lax.Precision.HIGHEST), x, w)
        return out, pull(cotangent)

    shapes = (jax.ShapeDtypeStruct((384, 512), jnp.bfloat16), jax.ShapeDtypeStruct((768, 512), jnp.bfloat16),
              jax.ShapeDtypeStruct((384, 768), jnp.float32))
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"), generation.routes() as routes:
        jax.jit(step).trace(*shapes).lower()
    assert ("grouped_matmul", "rime") in {(route.choice.value, route.kernel) for route in routes}


def test_a_rime_named_laid_products_entrywise_prologue_pulls_back_in_the_reverse_passs_role():
    """Row 19325: a laid bf16 product (`transpose_rhs`) whose operand an entrywise prologue (SiLU) formed
    ahead (`gemm`'s `applied`), differentiated under a call naming Rime's GEMMs: the prologue's pullback
    probe (`gemm_route._keeps_launch`, its `_case` and parts trial) asks its input gradient in the reverse
    pass's role (`GroupedCase.derived`, on the reverse options), so the input gradient reading the matrix
    the other way is handed to the ordinary products, where the probe refused it as a primal's."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.hooks import Hook

    def silu(rows):
        return jax.nn.silu(rows.astype(jnp.float32)).astype(rows.dtype)

    def step(x, w, cotangent):
        out, pull = jax.vjp(lambda x, w: gemm.gemm(x, w, None, transpose_rhs=True, prologue=Hook(silu),
                                                   applied=jax.lax.stop_gradient(silu(x)),
                                                   out_dtype=jnp.bfloat16), x, w)
        return out, pull(cotangent)

    shapes = [jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in ((384, 512), (768, 512), (384, 768))]
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(grouped_matmul="rime"), generation.routes() as routes):
        jax.jit(step).trace(*shapes).lower()
    assert ("grouped_matmul", "rime") in {(route.choice.value, route.kernel) for route in routes}


def test_routes_sum_in_fp32_and_store_the_token_dtype_directly():
    """Each token's routes' rows summed wide and rounded once to the tokens' dtype (row 12396: routes' 256 and
    -255.5, each rounded first, summed 0, not 0.5), as Rime's launch computes them."""
    from dew.nn.kernels import routed

    table = jnp.array([[2, 1], [0, 2]], jnp.int32)
    values = jnp.broadcast_to(jnp.array([2., -255.5, 256.], jnp.float32)[:, None], (3, 128))
    got = routed.gather_sum(values, table, dtype=jnp.bfloat16)
    expected = jnp.broadcast_to(jnp.array([0.5, 258.], jnp.bfloat16)[:, None], got.shape)
    np.testing.assert_array_equal(got, expected, strict=True)


def test_a_verdict_is_taken_again_only_where_the_facts_its_trace_read_answer_alike():
    """Rime's planner's verdict on a call's launches (`composites.verdict`) is one trace a key in a process,
    held beside the facts its trace read (`_facts.traced_fact`, a quantized model's rule at the layer among
    them): a second call alike takes it, its launches traced no more; a call whose fact answers otherwise
    asks the planner afresh and holds its own; the first answer again takes the first (row 20275)."""
    from dew import _facts
    from dew._rime import rows_dispatch
    from dew.nn.kernels import generation

    # The process's state the fact reads, and the traces' log: objects of this test's alone, which a launch's
    # key holds by identity (`composites.verdict_key`), so its fact alone tells a quantized layer's call.
    stated = types.SimpleNamespace(quantized=False)
    log = types.SimpleNamespace(traced=[])

    @_facts.traced_fact
    def quantized() -> bool:
        return stated.quantized

    def launch(logits):
        # The launch a quantized layer makes is another Sinkhorn's: its fact read as its launch is traced.
        log.traced.append(quantized())
        return rows_dispatch.rime_sinkhorn_fwd(logits, 4, 8 if log.traced[-1] else 4, 1e-6)

    logits = jax.ShapeDtypeStruct((64, 4, 4), jnp.float32)
    verdicts = []
    with generation.assumed("sm90"):
        for each in (False, False, True, True, False):
            stated.quantized = each
            verdicts.append(composites.verdict("sm_90a", launch, launch, logits))
    assert verdicts == [None] * 5 and log.traced == [False, True], (verdicts, log.traced)


def test_a_marked_span_planned_again_is_taken_with_the_verdicts_its_trace_collected():
    """A split decode plans both launches once per target. Each new query still reads its own logits."""
    import contextvars

    from dew._records import scoped

    pool = jnp.ones((1, 1024, 1, 128), jnp.bfloat16)
    lengths, sinks = jnp.ones(1, jnp.int32), jnp.zeros(4, jnp.float32)
    planned = collections.Counter()

    def heard(event, *, composite=None, target=None, **_):
        if event == "/dew/rime/plan":
            planned[target, composite] += 1

    # A fresh context even after another test has run the same shapes. New JIT callers each time
    # ensure it is the marked span that replays the two verdicts.
    with scoped(contextvars.ContextVar("decode"), value=True):
        jax.monitoring.register_event_listener(heard)
        try:
            first = {}
            for sm, value in (("sm_90a", 0), ("sm_90a", 1), ("sm_80", -1), ("sm_90a", -1)):
                query = jnp.full((1, 1, 4, 128), value, jnp.bfloat16)
                with composites.planned(sm) as verdicts:
                    result = jax.jit(lambda q: composites.attention_decode_split(
                        q, composites.DecodeCache(pool, pool), lengths, scale=math.log(3) / 128,
                        splits=2, sinks=sinks))(query)
                # At one live key and a zero sink the weight is sigmoid(value * log(3)).
                np.testing.assert_array_equal(result, jnp.full_like(query, 0.5 + value / 4), strict=True)
                calls = dict(verdicts)
                assert len(verdicts) == len(calls) == 2 and calls == first.setdefault(sm, calls)
        finally:
            jax.monitoring.unregister_event_listener(heard)
    assert planned == collections.Counter((sm, name) for sm, calls in first.items() for name in calls)


def test_a_launch_built_anew_each_call_takes_the_verdict_a_call_alike_asked():
    """A launch a call builds anew, a closure over its statics (a GEMM's, an attention call's), is keyed by
    what it computes, its code and what it closes over (`composites.verdict_key`): a second call alike takes
    the first's verdict, its launch traced once, its operand stated as a struct or as a tracer's aval, and a
    call closing over another static asks afresh."""
    from dew._rime import rows_dispatch
    from dew.nn import kv_cache, sharding
    from dew.nn.kernels import generation

    # The traces' log an object of this test's alone, keyed by its identity: no other call's launch closes
    # over it.
    log = types.SimpleNamespace(traced=[])

    def launch_of(iters: int):
        def launch(logits):
            log.traced.append(iters)
            return rows_dispatch.rime_sinkhorn_fwd(logits, 4, iters, 1e-6)
        return launch

    logits = jax.ShapeDtypeStruct((64, 4, 4), jnp.float32)
    aval = ShapedArray(logits.shape, logits.dtype)
    with generation.assumed("sm90"):
        first = launch_of(4)
        verdicts = [composites.verdict("sm_90a", first, first, logits)]
        with sharding.scanned_run(("layers",), 0), kv_cache.reaching(64), kv_cache.staged(stages=True):
            verdicts.extend(composites.verdict("sm_90a", launch, launch, operand)
                            for launch, operand in ((launch_of(4), logits), (launch_of(4), aval),
                                                    (launch_of(8), logits)))
    assert verdicts == [None] * 4 and log.traced == [4, 8], (verdicts, log.traced)


def test_deterministic_ops_ask_rimes_products_to_sum_their_depth_in_one_part(monkeypatch):
    """Under `--xla_gpu_deterministic_ops` a product sums its depth in one part (`_parts_asked`): blocks each
    adding their own part to the output as they end leave a sum no one order. A dense product and a kernel
    gradient of one output tile over a deep sum, which a B200's planner splits where nothing asks, ask Rime
    for one part (the composites' `requested_splits`, and the plan Rime makes of each; `tgmm_parts` alike),
    and two runs make one output bit for bit; without the flag neither asks, and Rime splits them."""
    import rime
    from jax._src.lib.mlir import ir

    from dew.nn.kernels.lowered import reached_operations, rime_launch

    rows, depth, width, tokens = 64, 16384, 128, 16384
    rng = np.random.default_rng(20348)
    x, w, a, b = (jnp.asarray(rng.standard_normal(shape), jnp.bfloat16)
                  for shape in ((rows, depth), (width, depth), (tokens, width), (tokens, width)))
    offsets = jnp.asarray([0, tokens], jnp.int32)
    shapes = {"rime.gemm": {"m": rows, "n": width, "k": depth},
              "rime.grouped_tgmm": {"m": tokens, "n": width, "k": width, "kind": "tgmm"}}

    def products(x, w, a, b, starts):
        return (composites.gemm(x, w, output_dtype=jnp.float32),
                composites.grouped_tgmm(a, b, starts, output_dtype=jnp.float32))

    def asked(operation):
        name = rime_launch(operation)
        if name not in shapes:
            return None
        stated = ir.DictAttr(operation.attributes["composite_attributes"])
        attrs = {stated[at].name: stated[at].attr for at in range(len(stated))}
        return name, ir.IntegerAttr(attrs["requested_splits"]).value if "requested_splits" in attrs else 0

    def planned(flags: str) -> dict[str, tuple[int, int]]:
        """Each product's asked parts (0 where it asks none) and the parts Rime plans of it."""
        monkeypatch.setenv("XLA_FLAGS", flags)
        # A function of its own each time: JAX keeps a function's trace, which read the flag as it was.
        lowered = jax.jit(lambda *operands: products(*operands)).lower(x, w, a, b, offsets)
        made = reached_operations(lowered, asked)
        return {name: (splits, rime.codegen_plan_gemm_launch(
                    "sm_100a", **shapes[name], output_dtype="f32", allow_split_k=True,
                    requested_splits=splits)["splits"])
                for name, splits in made}

    free = planned("")
    assert free.keys() == shapes.keys(), free
    assert all(asked == 0 and parts > 1 for asked, parts in free.values()), free
    assert composites.tgmm_parts("sm_100a", a, b, 1, gather_mode="none") > 1
    pinned = planned("--xla_gpu_deterministic_ops=true")
    assert pinned == {"rime.gemm": (1, 1), "rime.grouped_tgmm": (1, 1)}, pinned
    assert composites.tgmm_parts("sm_100a", a, b, 1, gather_mode="none") == 1
    first, again = (jax.jit(products)(x, w, a, b, offsets) for _ in range(2))
    for made, remade in zip(first, again, strict=True):
        np.testing.assert_array_equal(np.asarray(made), np.asarray(remade))


def test_a_paged_decodes_plan_is_its_devices_own_not_another_of_its_tag():
    """A paged decode step on two GPUs of one SM tag (row 20162), the second's blocks opting into less shared
    memory than a decode tile of its heads takes: the paged selector takes Rime's decode on the first and
    refuses it on the second, each plan made for its device whole (its tag, multiprocessors and opt-in shared
    memory, `rows_dispatch.target_facts`), never the first's held for their tag."""
    from dew.nn.kernels import generation, selection
    from dew.nn.kv_cache import PAGED, PagedCase

    case = PagedCase(heads=8, kv_heads=2, head_dim=128, value_dim=128, dtype=jnp.bfloat16, pool=jnp.bfloat16,
                     page_size=64, quantized=None, groups=1, head_shards=1, softcap=None, arithmetic=False,
                     named="auto", rows=2, queries=1, keys=256, windowed=False, sinks=False,
                     query_sinks=False)
    with generation.assumed("sm90"):
        assert selection.select(PAGED, case, "rime").kernel == "rime"
    with (generation.assumed(generation.gpu_target("sm90").replace(shared_limit=1024)),
          pytest.raises(selection.KernelRefused)):
        selection.select(PAGED, case, "rime")


def test_batched_gemm_uses_rime_native_batched_and_folds_column_bias_sides():
    """Vmapped plain `[B, M, K] @ [B, N, K]^T` dispatches to `rime.batched_gemm`, while vmapped GEMM with
    unbatched or mapped column bias sides folds into a single Rime GEMM launch without dropping to XLA."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels._gemm.hooks import ColumnLocal
    from dew.nn.kernels.hooks import Hook, Side

    batch, rows, depth, width = 4, 64, 128, 128
    rng = np.random.default_rng(20386)
    a = jnp.asarray(rng.integers(-2, 3, (batch, rows, depth)), jnp.bfloat16)
    b = jnp.asarray(rng.integers(-2, 3, (batch, width, depth)), jnp.bfloat16)
    bias_shared = jnp.asarray(rng.integers(-4, 5, (width,)), jnp.float32)
    bias_each = jnp.asarray(rng.integers(-4, 5, (batch, width)), jnp.float32)
    add_bias = ColumnLocal(lambda acc, side: (acc + side).astype(jnp.bfloat16), rows_local=True)

    plain_fn = jax.vmap(lambda x, w: gemm.gemm(x, w, transpose_rhs=True, out_dtype=jnp.bfloat16))
    shared_bias_fn = jax.vmap(
        lambda x, w: gemm.gemm(x, w, epilogue=Hook(add_bias, (Side(bias_shared, ('columns',)),)),
                               transpose_rhs=True, out_dtype=jnp.bfloat16),
        in_axes=(0, None))
    mapped_bias_fn = jax.vmap(
        lambda x, w, c: gemm.gemm(x, w, epilogue=Hook(add_bias, (Side(c, ('columns',)),)),
                                  transpose_rhs=True, out_dtype=jnp.bfloat16))

    a_spec = jax.ShapeDtypeStruct(a.shape, a.dtype)
    b_spec = jax.ShapeDtypeStruct(b.shape, b.dtype)
    b0_spec = jax.ShapeDtypeStruct(b.shape[1:], b.dtype)
    bias_each_spec = jax.ShapeDtypeStruct(bias_each.shape, bias_each.dtype)
    with (generation.assumed("sm90"), jax.default_device(generation.compile_only_gpus("sm90")[0])):
        plain_lowered = jax.jit(plain_fn).lower(a_spec, b_spec)
        shared_lowered = jax.jit(shared_bias_fn).lower(a_spec, b0_spec)
        mapped_lowered = jax.jit(mapped_bias_fn).lower(a_spec, b_spec, bias_each_spec)
        with generation.drawing():
            drawing_lowered = jax.jit(plain_fn).lower(a_spec, b_spec)
            drawing_mapped = jax.jit(mapped_bias_fn).lower(a_spec, b_spec, bias_each_spec)
    def rime_names(lowered):
        return {call.name.split("__")[0] for call in kernel_calls(lowered) if call.kind == "rime"}

    assert "batched_gemm" in rime_names(plain_lowered)
    assert "gemm" in rime_names(shared_lowered)
    assert "grouped_gmm" in rime_names(mapped_lowered)
    assert not rime_names(drawing_lowered) and not rime_names(drawing_mapped), (
        f"model drawing must take portable path for vmapped GEMM, got "
        f"{rime_names(drawing_lowered)} / {rime_names(drawing_mapped)}"
    )

    with generation.assumed("sm90", interpreted=True):
        got_plain = plain_fn(a, b)
        got_shared = shared_bias_fn(a, b[0])
        got_mapped = mapped_bias_fn(a, b, bias_each)
    ref_plain = jnp.einsum("bmk,bnk->bmn", a.astype(jnp.float32), b.astype(jnp.float32))
    ref_shared = jnp.einsum("bmk,nk->bmn", a.astype(jnp.float32), b[0].astype(jnp.float32)) + bias_shared
    ref_mapped = ref_plain + bias_each[:, None, :]
    np.testing.assert_array_equal(got_plain, ref_plain.astype(jnp.bfloat16))
    np.testing.assert_array_equal(got_shared, ref_shared.astype(jnp.bfloat16))
    np.testing.assert_array_equal(got_mapped, ref_mapped.astype(jnp.bfloat16))


def _assert_vmapped_hooks_and_forms(rng):
    """Vmapped biased `(1, N)` hook, vmapped `gemm_t` prologue side, and vmapped paired `SUMMED`."""
    from reference_error import assert_rows_near

    from dew.nn.kernels import fused_gemm, gemm, generation
    from dew.nn.kernels._gemm.hooks import ColumnLocal, StatedEpilogue
    from dew.nn.kernels.hooks import Hook, Side

    b_x = jnp.asarray(rng.standard_normal((3, 16, 64)) / 8, jnp.bfloat16)
    b_w = jnp.asarray(rng.standard_normal((3, 64, 128)) / 8, jnp.bfloat16)
    b_bias = jnp.asarray(rng.standard_normal((3, 1, 128)) / 8, jnp.bfloat16)
    bias_hook = ColumnLocal(lambda acc, b: acc + b.astype(jnp.float32), rows_local=True)
    with generation.assumed("sm103"):
        got_b = jax.vmap(lambda a, m, bi: gemm.gemm(
            a, m, epilogue=Hook(bias_hook, (Side(bi, (None, "columns")),)), out_dtype=jnp.bfloat16))(
                b_x, b_w, b_bias)
    want_b = (jnp.einsum("bmk,bkn->bmn", b_x.astype(jnp.float32), b_w.astype(jnp.float32))
              + b_bias.astype(jnp.float32)).astype(jnp.bfloat16)
    assert got_b.shape == (3, 16, 128)
    assert_rows_near(np.asarray(got_b, np.float64).reshape(-1, 128),
                     np.asarray(want_b, np.float64).reshape(-1, 128), "vmapped bias", scaled=2e-2)

    pro_s = jnp.asarray(rng.uniform(0.5, 1.5, (3, 64)), jnp.float32)
    pro_hook = ColumnLocal(lambda v, s: (v.astype(jnp.float32) * s).astype(jnp.bfloat16), rows_local=True)
    b_dy = jnp.asarray(rng.standard_normal((3, 16, 128)) / 8, jnp.bfloat16)
    with generation.assumed("sm103"):
        got_dw = jax.vmap(lambda a, dy, sc: gemm.gemm_t(
            a, dy, None, prologue=Hook(pro_hook, (Side(sc, ("depth",)),)), out_dtype=jnp.float32))(
                b_x, b_dy, pro_s)
    want_dw = jnp.einsum("bmk,bk,bmn->bkn", b_x.astype(jnp.float32), pro_s, b_dy.astype(jnp.float32))
    assert got_dw.shape == (3, 1, 64, 128)
    assert_rows_near(np.asarray(got_dw[:, 0], np.float64).reshape(-1, 128),
                     np.asarray(want_dw, np.float64).reshape(-1, 128), "vmapped gemm_t prologue", scaled=2e-2)

    sq_ep = ColumnLocal(StatedEpilogue(
        lambda g, u: ((jax.nn.silu(g) * u).astype(jnp.bfloat16), jnp.square(jax.nn.silu(g) * u)),
        out_forms=(None, fused_gemm.SUMMED)), rows_local=True)
    p_x = jnp.asarray(rng.standard_normal((4, 64, 64)) / 4, jnp.bfloat16)
    p_w1 = jnp.asarray(rng.standard_normal((64, 128)) / 4, jnp.bfloat16)
    p_w2 = jnp.asarray(rng.standard_normal((64, 128)) / 4, jnp.bfloat16)
    with generation.assumed("sm103"):
        sq_out, sq_part = jax.vmap(lambda a: gemm.gemm(
            a, p_w1, paired=p_w2, epilogue=Hook(sq_ep, ()),
            out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16, jnp.float32)))(p_x)
    assert sq_out.shape == (4, 64, 128) and sq_part.shape == (4, 4, 64)
    g_ref = np.einsum("bmk,kn->bmn", np.asarray(p_x, np.float64), np.asarray(p_w1, np.float64))
    u_ref = np.einsum("bmk,kn->bmn", np.asarray(p_x, np.float64), np.asarray(p_w2, np.float64))
    act_ref = (g_ref / (1.0 + np.exp(-g_ref))) * u_ref
    assert_rows_near(np.asarray(sq_out, np.float64).reshape(-1, 128),
                     act_ref.reshape(-1, 128), "vmapped paired activation", scaled=2e-2)
    block = fused_gemm.SUMMED.divisor
    part_ref = np.square(act_ref).reshape(4, 64, 128 // block, block).sum(axis=-1).transpose(0, 2, 1)
    assert_rows_near(np.asarray(sq_part, np.float64).reshape(-1, 64),
                     part_ref.reshape(-1, 64), "vmapped paired summed per block", scaled=2e-2)


def _assert_exact_tgmm_and_group_tiles(rng):
    """Exact TGMM beside cotangents, mixed out_dtypes paired product, tuple forms, and group_tiles."""
    from dew.nn.kernels import formats, fused_gemm, gemm, generation
    from dew.nn.kernels._gemm.hooks import ColumnLocal, StatedEpilogue
    from dew.nn.kernels.hooks import Hook, Side

    x = jnp.asarray(rng.standard_normal((32, 64)) / 4, jnp.bfloat16)
    w0 = jnp.asarray(rng.standard_normal((64, 128)) / 4, jnp.bfloat16)
    w1 = jnp.asarray(rng.standard_normal((64, 128)) / 4, jnp.bfloat16)
    cot0 = jnp.asarray(rng.standard_normal((32, 128)) / 4, jnp.float32)
    cot1 = jnp.asarray(rng.standard_normal((32, 128)) / 4, jnp.float32)
    cot_s = jnp.asarray(rng.standard_normal((4, 32)) / 4, jnp.float32)
    with generation.assumed("sm103"):
        def _mixed_pair(a, m0, m1):
            y0, y1 = gemm.gemm(a, m0, paired=m1, out_dtype=jnp.bfloat16,
                               out_dtypes=(jnp.bfloat16, jnp.float32),
                               precision=jax.lax.Precision.HIGHEST)
            return jnp.sum(y0.astype(jnp.float32) * cot0 + y1 * cot1), (y0, y1)

        def _mixed_ref(a, m0, m1):
            y0 = (a.astype(jnp.float32) @ m0.astype(jnp.float32)).astype(jnp.bfloat16)
            y1 = a.astype(jnp.float32) @ m1.astype(jnp.float32)
            return jnp.sum(y0.astype(jnp.float32) * cot0 + y1 * cot1), (y0, y1)

        (_, (my0, my1)), (mdx, mdw0, mdw1) = jax.jit(
            jax.value_and_grad(_mixed_pair, argnums=(0, 1, 2), has_aux=True))(x, w0, w1)
        (_, (ry0, ry1)), (rdx, rdw0, rdw1) = jax.jit(
            jax.value_and_grad(_mixed_ref, argnums=(0, 1, 2), has_aux=True))(x, w0, w1)
        assert my0.dtype == jnp.bfloat16 and my1.dtype == jnp.float32
        for tag, got, want in (("y0", my0, ry0), ("y1", my1, ry1), ("dx", mdx, rdx),
                               ("dw0", mdw0, rdw0), ("dw1", mdw1, rdw1)):
            assert_rows_near(np.asarray(got, np.float64), np.asarray(want, np.float64),
                             f"mixed paired exact {tag}", scaled=2e-2)

        tup_ep = ColumnLocal(StatedEpilogue(
            lambda acc: (acc.astype(jnp.bfloat16), jnp.square(acc)),
            out_forms=(None, tuple(fused_gemm.SUMMED))), rows_local=True)

        def _tup_loss(a, m):
            y, s = gemm.gemm(a, m, epilogue=Hook(tup_ep, ()), out_dtype=jnp.bfloat16,
                             out_dtypes=(jnp.bfloat16, jnp.float32))
            return jnp.sum(y.astype(jnp.float32) * cot0) + jnp.sum(s * cot_s), (y, s)

        def _tup_ref(a, m):
            acc = a.astype(jnp.float32) @ m.astype(jnp.float32)
            y = acc.astype(jnp.bfloat16)
            s = jnp.square(acc).reshape(32, 4, 32).sum(axis=-1).T
            return jnp.sum(y.astype(jnp.float32) * cot0) + jnp.sum(s * cot_s), (y, s)

        (_, (ty, ts)), (tdx, tdw) = jax.jit(
            jax.value_and_grad(_tup_loss, argnums=(0, 1), has_aux=True))(x, w0)
        (_, (rty, rts)), (rtdx, rtdw) = jax.jit(
            jax.value_and_grad(_tup_ref, argnums=(0, 1), has_aux=True))(x, w0)
        for tag, got, want in (("y", ty, rty), ("s", ts, rts), ("dx", tdx, rtdx), ("dw", tdw, rtdw)):
            assert_rows_near(np.asarray(got, np.float64), np.asarray(want, np.float64),
                             f"tuple form {tag}", scaled=2e-2)

        raw_a = jnp.asarray(rng.standard_normal((256, 128)), jnp.float32)
        raw_b = jnp.asarray(rng.standard_normal((256, 128)), jnp.float32)
        t_a = formats.MxFp8.quantized(raw_a, transpose=True)
        t_b = formats.MxFp8.quantized(raw_b, transpose=True)
        g_side = Side(jnp.asarray(rng.uniform(0.5, 1.5, (2, 128)), jnp.float32), ("groups", "columns"))
        g_hook = Hook(ColumnLocal(lambda acc, s: acc * s, rows_local=True), (g_side,))
        g_plan = gemm.gradient_plan(t_a, t_b, jnp.asarray([1, 1], jnp.int32), gemm.MXFP8, jnp.float32, g_hook)
        assert g_plan.route.kernel == "rime", g_plan.route


def _assert_partial_and_nonuniform_scaled(rng, x, w, blocks, nv_fn):
    """Partial single-group `blocks=[1]` zeros tail rows and Rime decompositions match XLA."""
    from dew.nn.kernels import gemm, generation, projections

    x256 = jnp.asarray(rng.standard_normal((256, 256)) / 8, jnp.bfloat16)
    dy256 = jnp.asarray(rng.standard_normal((256, 256)) / 8, jnp.bfloat16)
    with generation.assumed("sm103"):
        with generation.chosen(nvfp4_block="rime"):
            y_part, pull_part = jax.vjp(
                lambda a, b: projections.nvfp4_projection(a, b, blocks, out_dtype=jnp.bfloat16), x256, w)
            dx_part, _ = pull_part(dy256)
        with generation.chosen(nvfp4_block="xla"):
            y_xla, pull_xla = jax.vjp(
                lambda a, b: projections.nvfp4_projection(a, b, blocks, out_dtype=jnp.bfloat16), x256, w)
            dx_xla, _ = pull_xla(dy256)
    np.testing.assert_array_equal(np.asarray(y_part[128:]), np.zeros((128, 256), np.float32))
    np.testing.assert_array_equal(np.asarray(dx_part[128:]), np.zeros((128, 256), np.float32))
    np.testing.assert_array_equal(np.asarray(y_part), np.asarray(y_xla))
    np.testing.assert_array_equal(np.asarray(dx_part), np.asarray(dx_xla))

    lhs_fp8 = jnp.asarray(rng.standard_normal((128, 256)) / 4, jnp.float8_e4m3fn)
    w_fp8 = jnp.asarray(rng.standard_normal((1, 256, 256)) / 4, jnp.float8_e4m3fn)
    sizes = jnp.asarray([128], jnp.int32)
    row_s = jnp.asarray(rng.uniform(0.25, 1.5, (2, 128)), jnp.float32)
    col_s = jnp.asarray(rng.uniform(0.25, 1.5, (1, 2, 2)), jnp.float32)
    with (generation.assumed("sm90"), jax.default_device(generation.compile_only_gpus("sm90")[0])):
        bw_lowered = jax.jit(
            lambda a, b, rs, cs: gemm.blockwise_fp8_product(a, b, sizes, rs, cs, out_dtype=jnp.bfloat16)
        ).lower(lhs_fp8, w_fp8, row_s, col_s)
    bw_calls = [call for call in kernel_calls(bw_lowered)
                if call.kind == "rime" and call.name.split("__")[0] == "grouped_gmm"]
    assert bw_calls, kernel_calls(bw_lowered)
    assert any(shape == (1, 2, 2) for shape, _ in bw_calls[0].signature[0]), bw_calls[0].signature

    with generation.assumed("sm103"):
        with generation.chosen(nvfp4_block="rime"):
            nv_got = jax.jit(nv_fn)(x, w)
        with generation.chosen(nvfp4_block="xla"):
            nv_ref = jax.jit(nv_fn)(x, w)
    np.testing.assert_array_equal(np.asarray(nv_got), np.asarray(nv_ref))
    from reference_error import assert_rows_near

    with generation.assumed("sm90"):
        with generation.chosen(blockwise_fp8="rime"):
            bw_got = jax.jit(
                lambda a, b, rs, cs: gemm.blockwise_fp8_product(a, b, sizes, rs, cs, out_dtype=jnp.bfloat16)
            )(lhs_fp8, w_fp8, row_s, col_s)
        with generation.chosen(blockwise_fp8="xla"):
            bw_ref = jax.jit(
                lambda a, b, rs, cs: gemm.blockwise_fp8_product(a, b, sizes, rs, cs, out_dtype=jnp.bfloat16)
            )(lhs_fp8, w_fp8, row_s, col_s)
    assert_rows_near(np.asarray(bw_got, np.float64), np.asarray(bw_ref, np.float64),
                     "blockwise fp8 tiled step scales", scaled=1e-2)


def test_dense_scaled_projections_use_dense_gemm_native_nvfp4_scales_and_tiled_step_scales():
    """Dense single-group MXFP8/NVFP4 recipe projections and chains dispatch to `rime.gemm` (passing NVFP4
    tensor scales natively in fast mode, with zero device-to-host transfer under `transfer_guard`), partial
    blocks on rank-2 weights keep exact zero tail outputs/gradients, blockwise FP8 passes 128-column tiled
    step scales without repetition, and Rime decompositions match forced XLA on nonuniform scales."""
    from dew.nn.kernels import formats, generation, projections
    from dew.nn.numerics import LowPrecision, Numerics, projection_role

    rng = np.random.default_rng(20391)
    x = jnp.asarray(rng.standard_normal((128, 256)) / 8, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((256, 256)) / 8, jnp.bfloat16)
    blocks = jnp.asarray([1], jnp.int32)

    def recipe_fn(recipe):
        def run(a, b):
            with (generation.run_precision(Numerics(low_precision=LowPrecision(recipe=recipe))),
                  projection_role("mlp")):
                return projections.recipe_projection(a, b, out_dtype=jnp.bfloat16)

        return run

    def mx_chain_fn(a, g, u, d, names=None):
        with (generation.run_precision(Numerics(low_precision=LowPrecision(recipe="mxfp8"))),
              projection_role("mlp")):
            return projections.recipe_chain(a, u, d, lambda ga, ua: jax.nn.silu(ga) * ua,
                                            out_dtype=jnp.bfloat16, gate=g, names=names)

    mx_fn, nv_fn = recipe_fn("mxfp8"), recipe_fn("nvfp4")
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          jax.transfer_guard("disallow")):
        mx_lowered = jax.jit(mx_fn).lower(x, w)
        nv_lowered = jax.jit(nv_fn).lower(x, w)
        chain_lowered = jax.jit(lambda a, g, u, d: mx_chain_fn(a, g, u, d)).lower(x, w, w, w)
        kept_bwd_lowered = jax.jit(jax.grad(
            lambda a, g, u, d: jnp.sum(
                mx_chain_fn(a, g, u, d, names=("gate", "up", "hidden")).astype(jnp.float32)
            ),
            argnums=(0, 1, 2, 3),
        )).lower(x, w, w, w)
        chain_bwd_lowered = jax.jit(jax.grad(
            lambda a, g, u, d: jnp.sum(mx_chain_fn(a, g, u, d).astype(jnp.float32)),
            argnums=(0, 1, 2, 3),
        )).lower(x, w, w, w)
        traced_blocks_lowered = jax.jit(
            lambda a, b, bl: projections.nvfp4_projection(a, b, bl, out_dtype=jnp.bfloat16)
        ).lower(x, w, blocks)
        closed_traced = jax.jit(
            lambda a, b: projections.nvfp4_projection(a, b, blocks, out_dtype=jnp.bfloat16)
        ).trace(x, w)
    assert closed_traced is not None
    with generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]):
        closed_blocks_lowered = jax.jit(
            lambda a, b: projections.nvfp4_projection(a, b, blocks, out_dtype=jnp.bfloat16)
        ).lower(x, w)
    traced_prod = {call.name.split("__")[0]
                   for call in kernel_calls(traced_blocks_lowered) if call.kind == "rime"}
    closed_prod = {call.name.split("__")[0]
                   for call in kernel_calls(closed_blocks_lowered) if call.kind == "rime"}
    assert traced_prod & {"gemm", "grouped_gmm"}, traced_prod
    assert closed_prod & {"gemm", "grouped_gmm"}, closed_prod
    with generation.assumed("sm103"), generation.chosen(nvfp4_block="rime"):
        y_arg = jax.jit(
            lambda a, b, bl: projections.nvfp4_projection(a, b, bl, out_dtype=jnp.bfloat16)
        )(x, w, blocks)
        y_closed = jax.jit(
            lambda a, b: projections.nvfp4_projection(a, b, blocks, out_dtype=jnp.bfloat16)
        )(x, w)
    np.testing.assert_array_equal(np.asarray(y_closed), np.asarray(y_arg))
    q_x = formats.NvFp4Block.quantized(x)
    q_w = formats.NvFp4Block.quantized(w.T)
    ref_nv = (q_x.decoded(jnp.float32) * q_x.scale) @ (q_w.decoded(jnp.float32) * q_w.scale).T
    assert_rows_near(np.asarray(y_arg, np.float64), np.asarray(ref_nv, np.float64),
                     "nvfp4 closed vs argument group blocks", scaled=2e-2)
    mx_rime = {call.name.split("__")[0] for call in kernel_calls(mx_lowered) if call.kind == "rime"}
    nv_calls = [call for call in kernel_calls(nv_lowered)
                if call.kind == "rime" and call.name.split("__")[0] == "gemm"]
    nv_rime = {call.name.split("__")[0] for call in kernel_calls(nv_lowered) if call.kind == "rime"}
    chain_gemms = [call.name.split("__")[0] for call in kernel_calls(chain_lowered) if call.kind == "rime"]
    kept_gemms = [call.name.split("__")[0] for call in kernel_calls(kept_bwd_lowered) if call.kind == "rime"]
    bwd_gemms = [call.name.split("__")[0] for call in kernel_calls(chain_bwd_lowered) if call.kind == "rime"]
    assert "gemm" in mx_rime and "grouped_gmm" not in mx_rime, mx_rime
    assert nv_calls and "grouped_gmm" not in nv_rime, nv_rime
    assert chain_gemms.count("gemm") == 3 and "grouped_gmm" not in chain_gemms, chain_gemms
    assert "gemm" in kept_gemms and "grouped_gmm" not in kept_gemms, kept_gemms
    assert "gemm" in bwd_gemms and "grouped_gmm" not in bwd_gemms, bwd_gemms
    nv_in_shapes = [shape for shape, _ in nv_calls[0].signature[0]]
    assert nv_in_shapes.count((1,)) == 2 and (128,) not in nv_in_shapes, nv_calls[0].signature

    _assert_partial_and_nonuniform_scaled(rng, x, w, blocks, nv_fn)
    _assert_vmapped_hooks_and_forms(rng)
    _assert_exact_tgmm_and_group_tiles(rng)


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


def _assert_tgmm_ragged_decomp(rng):
    """`grouped_tgmm`'s decomposition: each group's rows transposed times its rows, between its offsets, an
    empty group's zero."""
    a_t = jnp.asarray(rng.standard_normal((12, 16)) / 4, jnp.bfloat16)
    b_t = jnp.asarray(rng.standard_normal((12, 24)) / 4, jnp.bfloat16)
    offs = jnp.asarray([2, 5, 5, 9], jnp.int32)
    got_tgmm = np.asarray(jax.jit(
        lambda a, b, o: composites.grouped_tgmm(a, b, o, output_dtype=jnp.float32)
    )(a_t, b_t, offs), np.float64)
    a64, b64 = np.asarray(a_t, np.float64), np.asarray(b_t, np.float64)
    want_tgmm = np.stack([a64[2:5].T @ b64[2:5], np.zeros((16, 24)), a64[5:9].T @ b64[5:9]])
    assert_rows_near(got_tgmm.reshape(-1, 24), want_tgmm.reshape(-1, 24),
                     "grouped_tgmm ragged decomp", scaled=1e-2)


def _assert_sharded_gemm_t_logical_locality(rng):
    """Verify `gemm_t` on Explicit column-sharded cotangent via live logical-program locality."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.nn.kernels import gemm, generation

    gpu_mesh = Mesh(generation.compile_only_gpus("sm103", 2), ("tp",), axis_types=(AxisType.Explicit,))
    rep_g = NamedSharding(gpu_mesh, P(None, None))
    col_g = NamedSharding(gpu_mesh, P(None, "tp"))
    gx = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16, sharding=rep_g)
    gdy = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16, sharding=col_g)
    collectives = ("all-gather", "all-reduce", "reduce-scatter", "all-to-all", "collective-permute")

    def _cast_ep(sums):
        return sums.astype(jnp.bfloat16)

    def _width_ep(sums):
        return sums / jnp.float32(sums.shape[-1])

    def _mean_ep(sums):
        return sums - jnp.mean(sums)

    def _coord_ep(sums):
        return sums + jnp.arange(sums.shape[-1], dtype=jnp.float32)[None, :]

    for label, fn in (("cast", _cast_ep), ("width", _width_ep)):
        with jax.set_mesh(gpu_mesh), generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"):
            low = jax.jit(lambda a, b, ep=fn: gemm.gemm_t(
                a, b, None, epilogue=ep, out_dtype=jnp.float32,
                precision=jax.lax.Precision.DEFAULT)).lower(gx, gdy)
            (mod,) = hlo.compiled_modules(low.compile())
        rime_calls = [c for c in kernel_calls(low) if c.kind == "rime"]
        assert [c.name.split("__")[0] for c in rime_calls] == ["grouped_tgmm"], (label, rime_calls)
        exchanges = [inst.opcode for inst in hlo.instructions(mod) if inst.opcode.startswith(collectives)]
        assert not exchanges, (label, exchanges)

    cpu_devs = jax.devices("cpu")
    assert len(cpu_devs) >= 2, cpu_devs
    cpu_mesh = Mesh(np.array(cpu_devs[:2]), ("tp",), axis_types=(AxisType.Explicit,))
    cx = jax.device_put(jnp.asarray(rng.standard_normal((64, 64)) / 4, jnp.bfloat16),
                        NamedSharding(cpu_mesh, P(None, None)))
    cdy = jax.device_put(jnp.asarray(rng.standard_normal((64, 128)) / 4, jnp.bfloat16),
                         NamedSharding(cpu_mesh, P(None, "tp")))
    raw = np.asarray(cx, np.float64).T @ np.asarray(cdy, np.float64)
    refs = (
        ("cast", _cast_ep, np.asarray(jnp.asarray(raw, jnp.bfloat16), np.float64)),
        ("width", _width_ep, raw / 128.0),
        ("mean", _mean_ep, raw - raw.mean()),
        ("coord", _coord_ep, raw + np.arange(128, dtype=np.float64)[None, :]),
    )
    for label, fn, want in refs:
        with jax.set_mesh(cpu_mesh):
            got = np.asarray(jax.jit(lambda a, b, ep=fn: gemm.gemm_t(
                a, b, None, epilogue=ep, out_dtype=jnp.float32,
                precision=jax.lax.Precision.DEFAULT))(cx, cdy)[0], np.float64)
        assert_rows_near(got, want, f"sharded gemm_t {label}", scaled=2e-2)


@COMPILES_ON_CPU
def test_tgmm_ragged_decomp_and_sharded_logical_locality():
    """Verify ragged `grouped_tgmm` decomposition and Explicit column-sharded `gemm_t` locality via the live
    translated logical program."""
    rng = np.random.default_rng(20730)
    _assert_tgmm_ragged_decomp(rng)
    _assert_sharded_gemm_t_logical_locality(rng)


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


@COMPILES_ON_CPU
def test_gemm_family_and_linear_ce_carry_accurate_policy_and_overrides():
    """`Numerics(forms='accurate')` propagates `accurate=True` across dense, grouped, gradient, batched,
    scaled, scaled-gradient, single-split GEMV, and fused linear-CE (both `linear_ce` and `linear_ce_merge`)
    launches while preserving explicit overrides."""
    from dew.nn import moe
    from dew.nn.kernels import formats, gemm, generation, linear_ce
    from dew.nn.kernels.hooks import Hook
    from dew.nn.numerics import Numerics

    x = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    dy = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    w_grp = jax.ShapeDtypeStruct((2, 128, 128), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((2,), jnp.int32)
    bx = jax.ShapeDtypeStruct((2, 64, 128), jnp.bfloat16)
    bw = jax.ShapeDtypeStruct((2, 128, 128), jnp.bfloat16)
    targets = jax.ShapeDtypeStruct((128,), jnp.int32)
    mx_blocks = jax.ShapeDtypeStruct((1,), jnp.int32)
    dec_x = jax.ShapeDtypeStruct((4, 128), jnp.bfloat16)
    dec_w = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    ep = Hook(lambda acc: acc / jnp.sqrt(acc * acc + jnp.float32(1.0)))

    def _bank1(mat):
        return jax.tree.map(lambda t: t[None], formats.MxFp8.quantized(mat.T))

    def _lower_family(forms: str, want_acc: bool):
        with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
              generation.run_precision(Numerics(forms=forms)),
              generation.chosen(grouped_matmul="rime", mxfp8="rime", linear_ce="rime"),
              moe.inference_exchanges()):
            return (
                ("dense", jax.jit(lambda a, b: gemm.gemm(
                    a, b, epilogue=ep, out_dtype=jnp.bfloat16)).lower(x, w),
                 [("rime.gemm", want_acc)]),
                ("grouped", jax.jit(lambda a, b, s: gemm.gemm(
                    a, b, s, epilogue=ep, out_dtype=jnp.bfloat16)).lower(x, w_grp, sizes),
                 [("rime.grouped_gmm", want_acc)]),
                ("tgmm", jax.jit(lambda a, b: gemm.gemm_t(
                    a, b, None, epilogue=ep, out_dtype=jnp.float32,
                    precision=jax.lax.Precision.DEFAULT)[0]).lower(x, dy),
                 [("rime.grouped_tgmm", want_acc)]),
                ("batched", jax.jit(lambda a, b: jax.vmap(
                    lambda ai, bi: gemm.gemm(ai, bi, transpose_rhs=True, out_dtype=jnp.bfloat16)
                )(a, b)).lower(bx, bw),
                 [("rime.batched_gemm", want_acc)]),
                ("gemv", jax.jit(lambda a, b: composites.splitk_gemv(
                    a, b, output_dtype=jnp.bfloat16)).lower(dec_x, dec_w),
                 [("rime.splitk_gemv", want_acc)]),
                ("scaled_dense", jax.jit(lambda a, b, bl: gemm.scaled_plan(
                    formats.MxFp8.quantized(a), _bank1(b), bl,
                    dtypes=(jnp.bfloat16,), epilogue=ep, dense=True)()).lower(x, w, mx_blocks),
                 [("rime.gemm", want_acc)]),
                ("scaled_grouped", jax.jit(lambda a, b, bl: gemm.scaled_plan(
                    formats.MxFp8.quantized(a), _bank1(b), bl,
                    dtypes=(jnp.bfloat16,), epilogue=ep, dense=False)()).lower(x, w, mx_blocks),
                 [("rime.grouped_gmm", want_acc)]),
                ("scaled_grad", jax.jit(lambda a, b, bl: gemm.gradient_plan(
                    formats.MxFp8.quantized(a.astype(jnp.float32), transpose=True),
                    formats.MxFp8.quantized(b.astype(jnp.float32), transpose=True),
                    bl, gemm.MXFP8, jnp.float32, ep)()).lower(x, dy, mx_blocks),
                 [("rime.grouped_tgmm", want_acc)]),
                ("linear_ce", jax.jit(lambda a, b, t: linear_ce.fused_linear_ce(
                    a, b, t, precision=linear_ce.BF16_HEAD, form=linear_ce.HeadForm())
                ).lower(x, w, targets),
                 [("rime.linear_ce", want_acc), ("rime.linear_ce_merge", want_acc)]),
                ("overrides", jax.jit(lambda a, b: (
                    composites.gemm(a, b, accurate=not want_acc, output_dtype=jnp.bfloat16),
                    composites.splitk_gemv(a[:4], b, requested_splits=4, output_dtype=jnp.float32),
                )).lower(x, w),
                 [("rime.gemm", not want_acc), ("rime.splitk_gemv", False)]),
            )

    for forms, want_acc in (("fast", False), ("accurate", True)):
        for label, low, expected in _lower_family(forms, want_acc):
            assert _composite_accurate_flags(low) == expected, (
                forms, label, _composite_accurate_flags(low))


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
        return (composites.swiglu(gate, up, accurate=not want),
                composites.attention_surface(query, query, query, scale=0.125, accurate=not want)[0])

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

