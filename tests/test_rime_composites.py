"""Behavioral end-to-end tests for `dew._rime.composites`: StableHLO emission + f64 parity.

Verifies that all 35 Stage 4 `rime.*` composites (1) emit exact `stablehlo.composite` ops
visible through `dew.nn.kernels.lowered.kernel_calls` with `kind == "rime"`, and (2) produce
numerically accurate forward and backward outputs through their portable JAX decompositions
and Dew's routed kernel seams (`router`, `routed`, `norm_swiglu`, `sparse_selection`, `short_conv`).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import itertools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from reference_error import assert_computes_the_oracle, assert_rows_near

from dew._rime import composites
from dew._rime.composites.chunked import CHUNK
from dew.nn.kernels.lowered import kernel_calls, kernel_launches
from dew.telemetry import hlo

NATIVE_RIME = pytest.mark.skipif(not composites.rime_composites_supported(),
                                 reason="selects or compiles Rime's native kernels, which this JAX build "
                                        "lowers no composite to (`rime_composites_supported`)")
"""The mark of a witness that needs the active JAX build to lower Rime's composites natively (post34 on Linux
x86_64), its fallback's own witnesses runnable everywhere."""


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
        ms = composites.mixed_sources(s, q, st0, sources=4, scaled=True, eps=1e-6)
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
    values 1 and 3 is exactly 1. Its operands as the call lays them are a launch Rime's B200 plan admits:
    traced for one, its plan (`common.composite_plan`) admits it."""
    from dew._rime import rows_dispatch
    from dew._rime.composites import common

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
        bias, state = anchoring or (None, None)
        return (composites.mixed_sources(v, q, s, sources=sources, bias=bias, known=k, valid=ok, state=state,
                                         scaled=True),)

    (found,) = _assert_emits_rime(read, values, query, starts, known, valid, *extra,
                                  expected_names={"mixed_sources"})
    planned, plan = [], common.composite_plan

    def spied(*arguments):
        found = plan(*arguments)
        planned.append((arguments[1], found["admitted"]))
        return found

    with monkeypatch.context() as patched:
        patched.setattr(rows_dispatch, "target_sm", lambda: "sm_100a")
        patched.setattr(common, "composite_plan", spied)
        # A function of its own, so its trace is the B200's, not the CPU's above.
        jax.jit(lambda *operands: read(*operands)).lower(values, query, starts, known, valid, *extra)
    assert planned == [("rime.mixed_sources", True)], planned
    assert found.dtype == (jnp.bfloat16 if anchored else jnp.float32)
    expected = _departed_f64(values, query, starts, sources=sources, eps=1e-6, known=known, valid=valid,
                             bias=extra[0] if anchored else None, state=extra[1] if anchored else None)
    form = "anchored" if anchored else "mixture"
    assert_rows_near(np.asarray(found, np.float32), expected.astype(np.float32), f"mixed_sources_{form}",
                     scaled=1e-2 if anchored else 1e-4)
    if not anchored:
        (two,) = _assert_emits_rime(
            lambda v, q, s: (composites.mixed_sources(v, q, s, sources=2),),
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
    memory blend's Rime launch against XLA's mix (`_check_recurrence_step_and_blend`)."""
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
    if composites.rime_composites_supported():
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


def test_dew_public_kernel_seams_emit_rime_composites(monkeypatch):
    """Dew's public selectors route eligible ops to `rime.*` on post34 and fall back cleanly on post31."""
    import platform
    import sys

    from dew.nn import activations, hyper_connections, linear, norms
    from dew.nn.kernels import generation, norm_swiglu, routed, router, selection

    if sys.platform == "linux" and platform.machine() == "x86_64":
        assert composites.rime_composites_supported()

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
    tc = jnp.asarray(rng.standard_normal((128, 4)), jnp.float32)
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
        y_bl = norm_swiglu.memory_blend(lni, mxi, rti, xi, lambda lane, m, r, t: lane, kernel="rime")
        rw, ri, rs, rc = router.routed(lgi, top_k=4, normalized=True, counted=True)
        yg = routed.gather_sum(xi, tbi, name="seam_gather", kernel="rime")
        return y_norm, y_sw, y_sk, y_bl, rw, ri, rs, rc, yg, yc

    if composites.rime_composites_supported():
        outs = _assert_emits_rime(
            run_seams, x, w, g, u, sk, logits, tbl, lanes, mix, rate, xc, tc, bc,
            expected_names={
                "row_norm_fwd", "swiglu", "sinkhorn", "mhc_stream_mix",
                "router", "gather_row", "depthwise_conv1d_fwd",
            })
        assert all(jnp.all(jnp.isfinite(o)) for o in outs if jnp.issubdtype(o.dtype, jnp.floating))

    # Named Pallas/Mosaic routes stay honored (never intercepted by Rime); a CrossPassMemory's fp32 `total`
    # beside bf16 `lanes` takes Rime's launch, whose planner admits a total of its own dtype, and a routed
    # sum from a wider `initial` into its rows' dtype stays on Pallas.
    with generation.assumed("sm100"):
        assert norm_swiglu.rms_kernel("pallas", x, w, jnp.bfloat16, fp32_statistics=True) == "pallas"
        mixed = norm_swiglu.blend_kernel("auto", lanes, mix, rate, x.astype(jnp.float32))
        assert mixed == ("rime" if composites.rime_composites_supported() else "pallas"), mixed
        with generation.chosen(routed_sum="pallas"):
            assert routed.routed_kernel(x, tbl, initial=jnp.zeros((4, 64), jnp.float32)) == "pallas"
        if composites.rime_composites_supported():
            with generation.chosen(routed_sum="rime"):
                assert routed.routed_kernel(x, tbl, initial=jnp.zeros((4, 64), jnp.float32)) == "pallas"
        with generation.chosen(rms_norm="pallas", routed_sum="pallas", memory_blend="pallas"):
            assert norm_swiglu.rms_kernel("auto", x, w, jnp.bfloat16, fp32_statistics=True) == "pallas"
            assert norm_swiglu.blend_kernel("auto", lanes, mix, rate, x) == "pallas"
            assert routed.routed_kernel(x, tbl) == "pallas"

    # Fallback contract (post31 / non-linux-x86_64): public seams select Pallas/Mosaic without Rime, and XLA
    # where Rime alone launches the family (SwiGLU, Sinkhorn).
    with monkeypatch.context() as mp:
        mp.setattr(composites, "rime_composites_supported", lambda: False)
        with generation.assumed("sm100"), generation.routes() as fallen:
            assert norm_swiglu.rms_kernel("auto", x, w, jnp.bfloat16, fp32_statistics=True) == "pallas"
            assert norm_swiglu.swiglu_kernel("auto", g, u) == "xla"
            assert norm_swiglu.sinkhorn_kernel("auto", sk, 4) == "xla"
            plain = router.RouterCase(whole=True, plain=True, experts=8, top_k=2, dtype=np.dtype(np.float32))
            assert selection.select(router.ROUTER, plain).kernel == "xla"
            assert norm_swiglu.blend_kernel("auto", lanes, mix, rate, x) == "pallas"
        # Never silent: each route Rime alone launches states its refusal, this jaxlib's.
        alone = [route for route in fallen if route.choice in (generation.Choice.SWIGLU,
                                                               generation.Choice.SINKHORN,
                                                               generation.Choice.ROUTER)]
        assert len(alone) == 3 and all(route.preferred == "rime" and route.refusal is not None
                                       and route.refusal.code == "rime_runtime" for route in alone), alone
        with generation.assumed("sm100", interpreted=True):
            fb_lowered = jax.jit(run_public).lower(x, w, g, u, sk, xc, tc, bc)
            fb_calls = kernel_calls(fb_lowered)
            assert not any(call.kind == "rime" for call in fb_calls), fb_calls
            fb_outs = fb_lowered.compile()(x, w, g, u, sk, xc, tc, bc)
            assert all(jnp.all(jnp.isfinite(o)) for o in fb_outs)
    _check_seam_numerical_parity(rng, x, g, w)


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
    from dew.nn.kernels.templates.axes import depth_blocks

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
                            jnp.bfloat16, (jnp.bfloat16,))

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
@NATIVE_RIME
def test_a_projection_reads_an_rms_seams_blocks_through_its_public_prologue_on_rimes_gemm():
    """Row 19640 through `gemm.gemm`'s own prologue: the projection after a hyper-connection seam names each
    stream's inverse RMS on its rows and blocks of the depth (`axes.depth_blocks`, a `[rows, streams]` side,
    one value a block) and the norm's weight on its depth, its hook taking each tile as a launch hands it (its
    dimensions of one given back, `Hooks.before`). Rime's GEMM takes it (a B300 compile-only), and
    interpreted, its value and every operand's gradient are the float64 program's, each block's value read
    over its depths."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.templates.axes import depth_blocks
    from dew.nn.kernels.templates.hooks import Hook, Side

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
@NATIVE_RIME
def test_an_epilogue_reading_a_vector_of_its_rows_traces_it_at_its_own_rank_on_rimes_gemm():
    """An epilogue whose side is one value a row (`('rows',)`, a vector), its hook broadcasting it across the
    columns itself (`broadcast_to(scale[:, None], acc.shape)`): Rime's element program traces the side at the
    rank a launch hands it (`Hooks.side_tiles`), so Rime's GEMM takes the product (a B300 compile-only), and
    interpreted its value is the program's, each row scaled by its own value."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.templates.hooks import Hook, Side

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


def test_an_element_program_rounds_each_narrow_operation_as_xla_does():
    """An epilogue computing in bf16 between fp32 values (its accumulator rounded to bf16, squared there, the
    square widened and subtracted from an fp32 side): Rime's element program rounds the square to bf16 as the
    hook's program states it, so its value (`hooks.apply`, the composites' decomposition, the kernel's same
    program) is that arithmetic's bit for bit, each operation rounded to its own type (NumPy's)."""
    from dew._rime import hooks

    def epilogue(acc, side):
        return side - jnp.square(acc.astype(jnp.bfloat16)).astype(jnp.float32) * 3.0

    rows, cols = 64, 96
    rng = np.random.default_rng(19863)
    acc = (1.0 + rng.random((rows, cols))).astype(np.float32)
    side = rng.standard_normal((rows, cols)).astype(np.float32)
    tile = jax.ShapeDtypeStruct(hooks.TILE, jnp.float32)
    program = hooks.program(epilogue, 1, [(tile, ("rows", "columns"))], ("rows", "columns"), jnp.float32,
                            (jnp.float32,))
    (got,) = hooks.apply(program, [jnp.asarray(acc)], [jnp.asarray(side)], rows=jnp.arange(rows)[:, None],
                         cols=jnp.arange(cols)[None, :])
    narrow = acc.astype(jnp.bfloat16).astype(np.float32)
    square = (narrow * narrow).astype(jnp.bfloat16).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(got), side - square * np.float32(3.0))


def test_an_epilogue_reads_each_entry_of_a_side_held_whole_where_it_lies():
    """An epilogue of sides held whole (`templates.axes.WHOLE_AXIS`, an adapter's packed tables: the three
    entries of a `[3, columns]` table, of a `[3, rows]` weight and of a `[3]` shift): Rime's element program
    reads each entry as its own part, or slot, of the side laid flat (`hooks.side_operands`), so its value
    (`hooks.apply`, the kernel's same program) is the hook's of each entry where it lies (row 19967)."""
    from dew._rime import hooks

    def epilogue(acc, tables, weights, shifts):
        for table, weight, shift in zip(tables, weights, shifts, strict=True):
            acc = acc + weight * table + shift
        return acc

    rows, cols, count = 64, 96, 3
    rng = np.random.default_rng(19967)
    acc, tables, weights, shifts = (rng.standard_normal(shape).astype(np.float32)
                                    for shape in ((rows, cols), (count, cols), (count, rows), (count,)))
    held = (("whole", "columns"), ("whole", "rows"), ("whole",))
    entry = (jax.ShapeDtypeStruct((hooks.TILE[1],), jnp.float32),
             jax.ShapeDtypeStruct((hooks.TILE[0], 1), jnp.float32), jax.ShapeDtypeStruct((), jnp.float32))
    tiles = [((each,) * count, axes) for each, axes in zip(entry, held, strict=True)]
    program = hooks.program(epilogue, 1, tiles, ("rows", "columns"), jnp.float32, (jnp.float32,))
    sides = hooks.side_operands([jnp.asarray(each) for each in (tables, weights, shifts)], held)
    (got,) = hooks.apply(program, [jnp.asarray(acc)], sides, rows=jnp.arange(rows)[:, None],
                         cols=jnp.arange(cols)[None, :])
    want = acc
    for table, weight, shift in zip(tables, weights, shifts, strict=True):
        want = want + weight[:, None] * table[None, :] + shift
    np.testing.assert_array_equal(np.asarray(got), want)


def test_an_element_program_declares_only_the_sides_its_hook_reads():
    """A hook need not read every side its call holds (a distillation's cotangent whose term folds away at a
    temperature): its element program declares only the sides it reads (`hooks.sides_read`), which its
    launch passes in order, so its value at each element (`hooks.apply`) is the hook's of those."""
    from dew._rime import hooks

    def epilogue(acc, unread, bias):
        del unread
        return acc + bias

    rows, cols = 64, 96
    rng = np.random.default_rng(19900)
    acc = rng.standard_normal((rows, cols)).astype(np.float32)
    bias = rng.standard_normal((cols,)).astype(np.float32)
    column = jax.ShapeDtypeStruct((hooks.TILE[1],), jnp.float32)
    sides = [(column, ("columns",))] * 2
    assert hooks.sides_read(epilogue, 1, sides, jnp.float32) == (False, True)
    program = hooks.program(epilogue, 1, sides, ("rows", "columns"), jnp.float32, (jnp.float32,))
    (got,) = hooks.apply(program, [jnp.asarray(acc)], [jnp.asarray(bias)], rows=jnp.arange(rows)[:, None],
                         cols=jnp.arange(cols)[None, :])
    np.testing.assert_array_equal(np.asarray(got), acc + bias)


@COMPILES_ON_CPU
@NATIVE_RIME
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
@NATIVE_RIME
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

    def selected(q, k, v, cotangent, start, end):
        spans = composites.Spans(start, end)
        out, lse, tail = composites.attention_surface(q, k, v, spans=spans, reads=reads, **given)
        (delta,) = composites.attention_surface_delta(q, k, v, cotangent, out, lse, tail, spans=spans,
                                                      **given)
        return out, *composites.attention_surface_backward(q, k, v, cotangent, lse, tail, delta, spans=spans,
                                                           reads=reads, **given)

    chosen = 2.0 * batch * sum(min(query + 1, reads) for query in range(length))
    hardware = 3 * chosen * (head + head) + chosen * head
    counted(selected, [*operands, *[((batch, length), jnp.int32)] * 2], three,
            (3 * chosen * (head + head), hardware, 0, hardware))

    tokens, columns, groups = 512, 128, 4
    product = 2.0 * tokens * depth * columns
    counted(lambda a, b, offsets: composites.grouped_tgmm(a, b, offsets),
            (((tokens, depth), jnp.bfloat16), ((tokens, columns), jnp.bfloat16), ((groups + 1,), jnp.int32)),
            lambda launched: launched == ["grouped_tgmm"], (product, product, 0, product))


@COMPILES_ON_CPU
@NATIVE_RIME
def test_a_grouped_epilogue_holds_its_zero_sums_value_on_rows_past_traced_groups_on_rimes_gemm():
    """A grouped product through an epilogue whose group sizes are traced (a capacity's routing, its last rows
    no group's): Rime's grouped GEMM takes it (a B300 compile-only), and run on the host (its composites'
    decompositions) every row past the groups holds the epilogue of a zero sum at the last group's place, as
    XLA's program of the call does, where Rime's kernel writes zeros there (row 19865)."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.templates.hooks import Hook, Side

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
@NATIVE_RIME
def test_a_named_fused_epilogue_runs_inside_rimes_gemm():
    """A product whose epilogue the call names fused (`gemm_epilogue="fused"`, the stage its launch must run)
    on Rime's GEMMs named too: Rime's GEMM runs the epilogue in its launch, the stage credited to the plan
    that admits it (a B300 compile-only), never refused for a launch that runs it (row 19866)."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.templates.hooks import Hook

    def project(x, w):
        return gemm.gemm(x, w, None, transpose_rhs=True, out_dtype=jnp.bfloat16,
                         epilogue=Hook(lambda acc: acc * 2.0), stages=(generation.Choice.GEMM_EPILOGUE,))

    specs = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((128, 512), jnp.bfloat16))
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(grouped_matmul="rime", gemm_epilogue="fused")):
        lowered = jax.jit(project).lower(*specs)
    assert [call.name for call in kernel_calls(lowered) if call.kind == "rime"] == ["gemm"]


@COMPILES_ON_CPU
def test_mxfp8_dense_gemm_with_e8m0_scales_emits_native_rime_binary():
    """Dense MXFP8 `rime.gemm` with `float8_e8m0fnu` scales runs portable fallback everywhere and
    compiles to a zero-spill native Rime cubin on compile-only sm100 when Rime composites are supported."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import assembled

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

    if composites.rime_composites_supported():
        specs = (
            jax.ShapeDtypeStruct((256, 256), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((256, 256), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((256, 8), jnp.float8_e8m0fnu),
            jax.ShapeDtypeStruct((256, 8), jnp.float8_e8m0fnu),
        )
        compiled = lowered_for(dense_mx, specs, "sm100").compile()
        binaries = [b for b in assembled.binaries(compiled) if b.kind == "rime" and "gemm" in b.kernel]
        assert binaries and all(b.spills == 0 for b in binaries), assembled.binaries(compiled)


def test_rime_composites_survive_checkify_and_round_pre_act():
    """`checkify.user_checks` preserves `rime.*` composites, and `round_pre_act` rounds gate/up."""
    from jax.experimental import checkify

    rng = np.random.default_rng(19303)
    x = jnp.asarray(rng.standard_normal((8, 64)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(0.5, 1.5, (64,)), jnp.bfloat16)
    logits = jnp.asarray(rng.standard_normal((4, 16)), jnp.float32)

    def checked_step(xi, wi, lgi):
        y_n, _ = composites.row_norm_fwd(xi, weight=wi, kind="rmsnorm", eps=1e-6)
        rw, ri, rs = composites.router(lgi, top_k=4, renormalize=True, emit_counts=False)
        return y_n, rw, ri, rs

    if composites.rime_composites_supported():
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
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import assembled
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
    assert any("_act" in b.kernel for b in act_bins) and all(b.spills == 0 for b in act_bins), act_bins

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
                wl, b_layout="kn", output_dtype="bf16"),
            mesh=mesh2, in_specs=ep_in_specs, out_specs=P("fsdp", None),
        )(x, o, io_, ss_, oo_, rs_, w)
    ).lower(
        jax.ShapeDtypeStruct((256, 128), jnp.bfloat16, sharding=s_row),
        jax.ShapeDtypeStruct((256, 128), jnp.bfloat16, sharding=s_row),
        *(jax.ShapeDtypeStruct((4,), jnp.int32, sharding=s_off),) * 4,
        jax.ShapeDtypeStruct((128, 128), jnp.bfloat16, sharding=NamedSharding(mesh2, P())),
    ).compile()) if b.kind == "rime"]
    assert ep_bins and all(b.spills == 0 for b in ep_bins), ep_bins


@COMPILES_ON_CPU
@pytest.mark.mesh(devices=2)
def test_pipelined_bf16_compile_ahead_on_sm103_stages_rime_composites(monkeypatch):
    """Pipelined 4-layer bf16 `compile_ahead` on `MeshSpec(stage=2)` compiles plain & scanned,
    emits native compiled Rime forward+backward launches in stage-local sm103 programs when supported,
    holds gradient parity, and keeps post31 fallback clean. Its heads are 16 wide (4 over 2 of a 64-wide
    model): Rime's attention plans heads in steps of 16."""
    import optax
    from model_support import TINY_DECODER
    from test_frontier_composition import lowered_step
    from token_support import token_rows

    from dew.nn.kernels import generation, norm_swiglu
    from dew.nn.kernels.templates import assembled
    from dew.objectives.lm import LMObjective
    from dew.registry import models
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
    from dew.training.ahead import compile_ahead

    mesh = MeshSpec(stage=2).build(generation.compile_only_gpus("sm103", 2, 2**36))
    model = models.build(
        "causal_transformer", vocab_size=96,
        **{**TINY_DECODER, "emb_features": 64, "num_layers": 4, "dtype": "bfloat16"}, num_kv_heads=2)
    batch = token_rows(96, 8, 17)
    supported = composites.rime_composites_supported()
    for scan_mode in ("plain", "scanned"):
        trainer = Trainer(
            LMObjective(model, 16), optax.adam(1e-3), key=jax.random.key(0), mesh=mesh,
            advanced=TrainerAdvanced(layout=Layout(min_shard=256)), microbatches=2)
        with generation.routes() as routes, generation.chosen(layer_scan=scan_mode):
            ahead = compile_ahead(trainer, batch)
        assert ahead.starts, scan_mode
        selected = {(route.choice, route.kernel) for route in routes}
        if supported:
            assert ("swiglu", "rime") in selected, (scan_mode, selected)
            for spec in (MeshSpec(), MeshSpec(stage=2)):
                with generation.chosen(layer_scan=scan_mode):
                    step_lowered = lowered_step(model, "sm103", 2, spec, 16)
                step_compiled = step_lowered.compile()
                rime_bins = [b for b in assembled.binaries(step_compiled) if b.kind == "rime"]
                assert any("bwd" not in b.kernel for b in rime_bins), (scan_mode, spec, rime_bins)
                assert any("bwd" in b.kernel for b in rime_bins), (scan_mode, spec, rime_bins)
                assert all(b.spills == 0 for b in rime_bins), (scan_mode, spec, rime_bins)
        else:
            assert not any(kernel == "rime" for _, kernel in selected), (scan_mode, selected)

    # Separate post31 fallback check: with Rime composite support disabled, lowering
    # selects zero Rime routes and emits zero Rime composites.
    with monkeypatch.context() as mp:
        mp.setattr(composites, "rime_composites_supported", lambda: False)
        with generation.routes() as fb_routes, generation.chosen(layer_scan="scanned"):
            fb_lowered = lowered_step(model, "sm103", 2, MeshSpec(stage=2), 16)
        assert not any(route.kernel == "rime" for route in fb_routes), fb_routes
        assert not any(call.kind == "rime" for call in kernel_calls(fb_lowered))

    if supported:
        from flax import linen as nn

        _check_sm103_post35_native_contracts()

        from dew.mesh import DEFAULT_RULES

        tokens = jnp.asarray(batch["text"][:, :-1])

        def step_loss(variables):
            logits = model.apply(variables, tokens, train=False)
            assert isinstance(logits, jax.Array)
            return jnp.mean(logits.astype(jnp.float32) ** 2)

        xla_other = {
            "layer_scan": "scanned", "attention": "xla", "rms_norm": "xla", "grouped_matmul": "xla",
            "gemm_epilogue": "xla", "gemm_prologue": "xla", "gated_mlp": "apart", "gate_up": "apart",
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
            "auto", x_spec, w_spec, jnp.bfloat16, fp32_statistics=True) == ("rime" if supported else "pallas")
        assert norm_swiglu.swiglu_kernel("auto", x_spec, x_spec) == ("rime" if supported else "xla")


def _check_gdn64_model_decode(supported: bool) -> None:
    """An FP32 64-wide GatedDeltaNet decode on Rime's staged step, named, against XLA's; a Mamba-2 step
    against XLA's."""
    from dew.nn import linear
    from dew.nn.inputs import MixerCall
    from dew.nn.kernels import generation

    gdn64 = linear.GatedDeltaNet(
        emb_features=64, num_k_heads=2, num_v_heads=2, head_k_dim=64, head_v_dim=64,
        conv_kernel=4, chunk_size=4, dtype=jnp.float32)
    x_tok = jax.random.normal(jax.random.key(19445), (2, 1, 64), jnp.float32) * 0.2
    gdn_vars = gdn64.init(jax.random.key(19445), x_tok)
    _, gdn_cache = gdn64.apply(gdn_vars, x_tok, MixerCall(decode=True), mutable=["cache"])
    gdn_stateful = {**gdn_vars, **gdn_cache}
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("data",))
    named = generation.chosen(delta_decode="rime") if supported else contextlib.nullcontext()
    with jax.set_mesh(mesh), generation.assumed("sm103"), named:
        gdn_lowered = jax.jit(
            lambda v, xi: gdn64.apply(v, xi, MixerCall(decode=True), mutable=["cache"]),
        ).lower(gdn_stateful, x_tok)
        gdn_out, gdn_after = gdn64.apply(
            gdn_stateful, x_tok, MixerCall(decode=True), mutable=["cache"])
    with jax.set_mesh(mesh), generation.assumed("sm103"), generation.chosen(delta_decode="xla"):
        ref_out, ref_after = gdn64.apply(
            gdn_stateful, x_tok, MixerCall(decode=True), mutable=["cache"])
    if supported:
        assert "recurrence_step_staged" in {call.name for call in kernel_calls(gdn_lowered)}
    assert_rows_near(
        np.asarray(gdn_out, np.float32), np.asarray(ref_out, np.float32), "gdn64_out", scaled=2e-2)
    assert_rows_near(
        np.asarray(gdn_after["cache"]["recurrent_state"], np.float32).reshape(-1, 64),
        np.asarray(ref_after["cache"]["recurrent_state"], np.float32).reshape(-1, 64),
        "gdn64_state", scaled=2e-2)

    from dew.nn.mixers import mamba2

    prng = jax.random.key(19449)
    ssd_x = jax.random.normal(prng, (2, 1, 2, 16), jnp.float32) * 0.2
    ssd_dt = jnp.full((2, 1, 2), 2.5, jnp.float32)
    ssd_a = -jnp.full((2,), 0.3, jnp.float32)
    ssd_b = jax.random.normal(jax.random.fold_in(prng, 1), (2, 1, 1, 16), jnp.float32) * 0.2
    ssd_c = jax.random.normal(jax.random.fold_in(prng, 2), (2, 1, 1, 16), jnp.float32) * 0.2
    ssd_d = jnp.full((2,), 0.4, jnp.float32)
    ssd_h = jax.random.normal(jax.random.fold_in(prng, 3), (2, 2, 16, 16), jnp.float32) * 0.1
    with jax.set_mesh(mesh), generation.assumed("sm103"):
        got_ssd, got_ssd_h = mamba2.decoded_ssd(ssd_x, ssd_dt, ssd_a, ssd_b, ssd_c, ssd_d, held=ssd_h)
    with jax.set_mesh(mesh), generation.assumed("sm103"), generation.chosen(delta_decode="xla"):
        ref_ssd, ref_ssd_h = mamba2.decoded_ssd(ssd_x, ssd_dt, ssd_a, ssd_b, ssd_c, ssd_d, held=ssd_h)
    assert_rows_near(
        np.asarray(got_ssd, np.float32).reshape(-1, 16),
        np.asarray(ref_ssd, np.float32).reshape(-1, 16), "mamba2_ssd_out", scaled=1e-4)
    assert_rows_near(
        np.asarray(got_ssd_h, np.float32).reshape(-1, 16),
        np.asarray(ref_ssd_h, np.float32).reshape(-1, 16), "mamba2_ssd_state", scaled=1e-4)


def _check_plain_rime_step() -> None:
    """A state past the staged step's plan (fp32, keys of 128 and values of 512 on an H100) takes the plain
    `rime.recurrence_step`, its meaning given the composite's attributes as every decomposition is, against
    `step_reference`."""
    from dew.nn import linear
    from dew.nn.kernels import generation, recurrence

    batch_size, heads = 2, 2
    prng = jax.random.key(42)
    log_g = -jnp.abs(jax.random.normal(jax.random.fold_in(prng, 4), (batch_size, heads), jnp.float32)) * 0.2
    beta = jax.nn.sigmoid(jax.random.normal(jax.random.fold_in(prng, 5), (batch_size, heads), jnp.float32))
    draw = functools.partial(jax.random.fold_in, prng)
    wide_state = jax.random.normal(draw(21), (batch_size, heads, 128, 512), jnp.float32) * 0.1
    wide_q, wide_k = (jax.random.normal(draw(at), (batch_size, heads, 128), jnp.bfloat16) * 0.2
                      for at in (22, 23))
    wide_v = jax.random.normal(draw(24), (batch_size, heads, 512), jnp.bfloat16)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("data",))
    with jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(delta_decode="rime"):
        plain = functools.partial(linear.decode_step, linear.STEP, active=None)
        lowered = jax.jit(plain).lower(wide_state, wide_q, wide_k, wide_v, log_g, beta)
        assert "recurrence_step" in {call.name for call in kernel_calls(lowered)}
        got_out, got_state = plain(wide_state, wide_q, wide_k, wide_v, log_g, beta)
    ref_out, _, ref_state = recurrence.step_reference(linear.STEP, recurrence.Step(
        wide_state, query=wide_q, key=wide_k, value=wide_v, log_decay=log_g, beta=beta))
    assert_rows_near(np.asarray(got_out, np.float32), np.asarray(ref_out, np.float32),
                     "plain_out", scaled=2e-2)
    assert_rows_near(np.asarray(got_state, np.float32).reshape(-1, 512),
                     np.asarray(ref_state, np.float32).reshape(-1, 512), "plain_state",
                     scaled=2e-2)


def _check_recurrence_step_and_blend(supported: bool, monkeypatch) -> None:
    from dew.nn import linear, pass_rules
    from dew.nn.kernels import generation, norm_swiglu, recurrence

    hooks = linear.STEP
    batch_size, heads, key_dim, val_dim = 2, 2, 16, 16
    prng = jax.random.key(42)
    query = jax.random.normal(prng, (batch_size, heads, key_dim), jnp.bfloat16) * 0.2
    key_t = jax.random.normal(jax.random.fold_in(prng, 1), (batch_size, heads, key_dim), jnp.bfloat16) * 0.2
    value = jax.random.normal(jax.random.fold_in(prng, 2), (batch_size, heads, val_dim), jnp.bfloat16) * 0.2
    state = jax.random.normal(
        jax.random.fold_in(prng, 3), (batch_size, heads, key_dim, val_dim), jnp.float32) * 0.1
    log_g = -jnp.abs(jax.random.normal(jax.random.fold_in(prng, 4), (batch_size, heads), jnp.float32)) * 0.2
    beta = jax.nn.sigmoid(jax.random.normal(jax.random.fold_in(prng, 5), (batch_size, heads), jnp.float32))
    mask = jnp.asarray([True, False], dtype=jnp.bool_)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices("cpu")[:1]), ("data",))
    named = generation.chosen(delta_decode="rime") if supported else contextlib.nullcontext()
    # A linear memory's write-gated step (`memory.py`'s on a dot objective) beside the delta rule's: its
    # staged meaning reads its write gate as the launch does.
    write_gated = recurrence.Hooks(decay='scalar', delta=False, write_gate=True)
    with jax.set_mesh(mesh):
        with generation.assumed("sm103"):
            with named:
                for form, active in itertools.product((linear.STEP, write_gated), (None, mask)):
                    stepped = functools.partial(linear.decode_step, form, active=active)
                    lowered = jax.jit(stepped).lower(state, query, key_t, value, log_g, beta)
                    if supported:
                        assert "recurrence_step_staged" in {call.name for call in kernel_calls(lowered)}
                    got_out, got_state = linear.decode_step(
                        form, state, query, key_t, value, log_g, beta, active)
                    ref_out, _, ref_state = recurrence.step_reference(
                        form,
                        recurrence.Step(
                            state, query=query, key=key_t, value=value, log_decay=log_g, beta=beta,
                            active=active))
                    assert_rows_near(
                        np.asarray(got_out, np.float32), np.asarray(ref_out, np.float32),
                        "stepped_out", scaled=2e-2)
                    assert_rows_near(
                        np.asarray(got_state, np.float32), np.asarray(ref_state, np.float32),
                        "stepped_state", scaled=2e-2)
                    if active is not None:
                        np.testing.assert_array_equal(np.asarray(got_out[1]), 0.0)
                        np.testing.assert_array_equal(np.asarray(got_state[1]), np.asarray(state[1]))

            # Post31 / non-Rime fallback: narrow 16x16 GDN decode routes cleanly to step_reference
            # through `decode_step` instead of attempting Mosaic with 2 heads.
            with monkeypatch.context() as mp:
                mp.setattr(composites, "rime_composites_supported", lambda: False)
                fb_lowered = jax.jit(
                    lambda state_in, query_in, key_in, val_in, decay_in, write_in: linear.decode_step(
                        hooks, state_in, query_in, key_in, val_in, decay_in, write_in, None),
                ).lower(state, query, key_t, value, log_g, beta)
                assert not any(call.kind == "rime" for call in kernel_calls(fb_lowered))
                fb_out, fb_state = linear.decode_step(
                    hooks, state, query, key_t, value, log_g, beta, None)
                ref0_out, _, ref0_state = recurrence.step_reference(
                    hooks, recurrence.Step(
                        state, query=query, key=key_t, value=value, log_decay=log_g, beta=beta))
                assert_rows_near(
                    np.asarray(fb_out, np.float32), np.asarray(ref0_out, np.float32),
                    "post31_decode_out", scaled=2e-2)
                assert_rows_near(
                    np.asarray(fb_state, np.float32), np.asarray(ref0_state, np.float32),
                    "post31_decode_state", scaled=2e-2)

            f_shape = (batch_size, 1, heads, 128)
            fold_q = jax.random.normal(jax.random.fold_in(prng, 11), f_shape, jnp.bfloat16) * 0.2
            fold_k = jax.random.normal(jax.random.fold_in(prng, 12), f_shape, jnp.bfloat16) * 0.2
            fold_v = jax.random.normal(jax.random.fold_in(prng, 13), f_shape, jnp.bfloat16) * 0.2
            fold_h = jax.random.normal(
                jax.random.fold_in(prng, 14), (batch_size, heads, 128, 128), jnp.float32) * 0.1
            state_only = recurrence.Step(
                fold_h, query=fold_q, key=fold_k, value=fold_v,
                log_decay=log_g[:, None], beta=beta[:, None])
            lowered_fold = jax.jit(
                lambda op: recurrence.steps(hooks, op, last=True, outputs=False)
            ).trace(state_only).lower(lowering_platforms=("cuda",))
            fold_calls = kernel_calls(lowered_fold)
            fold_names = {call.name for call in fold_calls}
            # A fold writes the last state alone and no output, in Rime's staged step (rows 19786, 19792).
            assert "recurrence_step_staged" in fold_names, fold_calls
            assert not [call for call in fold_calls if call.kind == "mosaic_gpu"], fold_calls
            fold_out_leaves = jax.tree.leaves(lowered_fold.out_info)
            assert len(fold_out_leaves) == 1 and fold_out_leaves[0].shape == fold_h.shape, fold_out_leaves

        fold_out, _, fold_state = recurrence.steps(hooks, state_only, last=True, outputs=False)
        assert fold_out is None
        _, _, ref_fold = recurrence.step_reference(
            hooks, recurrence.Step(
                fold_h, query=fold_q[:, 0], key=fold_k[:, 0], value=fold_v[:, 0],
                log_decay=log_g, beta=beta))
        assert_rows_near(
            np.asarray(fold_state, np.float32).reshape(-1, 128),
            np.asarray(ref_fold, np.float32).reshape(-1, 128),
            "fold_state", scaled=2e-2)

    lanes = jax.random.normal(jax.random.fold_in(prng, 6), (4, 2, 8, 32), jnp.bfloat16)
    mixing = jax.nn.softmax(
        jax.random.normal(jax.random.fold_in(prng, 7), (2, 8, 4, 4), jnp.float32), axis=-1)
    rate = jax.nn.sigmoid(jax.random.normal(jax.random.fold_in(prng, 8), (2, 8, 4), jnp.float32))
    cotangent = jax.random.normal(jax.random.fold_in(prng, 10), lanes.shape, jnp.bfloat16)
    # The total in the lanes' dtype, and in f32 beside bf16 lanes: each gradient in its operand's dtype.
    for total_dtype in (jnp.bfloat16, jnp.float32):
        total = jax.random.normal(jax.random.fold_in(prng, 9), (2, 8, 32), total_dtype)
        out_r, pull_r = jax.vjp(
            lambda lanes_in, mix_in, rate_in, total_in: norm_swiglu.memory_blend(
                lanes_in, mix_in, rate_in, total_in, pass_rules.mixed_lanes, kernel="rime"),
            lanes, mixing, rate, total)
        out_x, pull_x = jax.vjp(pass_rules.mixed_lanes, lanes, mixing, rate, total)
        name = jnp.dtype(total_dtype).name
        assert_rows_near(np.asarray(out_r, np.float32), np.asarray(out_x, np.float32), f"blend_out_{name}",
                         scaled=2e-2)
        pulled = pull_r(cotangent)
        assert [each.dtype for each in pulled] == [each.dtype for each in (lanes, mixing, rate, total)]
        for idx, (got, want) in enumerate(zip(pulled, pull_x(cotangent), strict=True)):
            assert_rows_near(np.asarray(got, np.float32), np.asarray(want, np.float32),
                             f"blend_grad_{idx}_{name}", scaled=3e-2)


def test_rime_supplied_total_fusion_decode_and_blend_contracts(monkeypatch):
    """The supplied-total consumer contract (a pinned rms_norm='rime' through squared_product), each family's
    Rime launch named at its geometries taking the call (a [4, 4] Sinkhorn, a 12-lane memory blend, sm90/sm103
    routed sums, an FP32 64-wide GDN decode against XLA's), decode on XLA where the host has no Rime
    composites, and shared memory-blend backward parity. The 8192-expert router and the 24-channel conv are
    their public flows' (router_matrix's cells, test_short_conv's narrow conv on Rime). Which kernel a call
    takes unnamed is its selector's measured choice, not this test's."""
    from dew.nn import linear
    from dew.nn.kernels import generation, norm_swiglu, projections, routed, selection, short_conv
    from dew.nn.norms import RMSNorm

    supported = composites.rime_composites_supported()
    with generation.assumed("sm103"):
        x_spec = jax.ShapeDtypeStruct((64, 128), jnp.bfloat16)
        w_spec = jax.ShapeDtypeStruct((128,), jnp.bfloat16)
        assert norm_swiglu.consumes_supplied_total("pallas", x_spec, w_spec, jnp.bfloat16)
        assert not norm_swiglu.consumes_supplied_total("rime", x_spec, w_spec, jnp.bfloat16)
        sand_rows = jax.ShapeDtypeStruct((4096, 2048), jnp.bfloat16)
        sand_w = jax.ShapeDtypeStruct((2048, 2048), jnp.bfloat16)
        sand_norm = RMSNorm(implementation="auto")
        sand_req = sand_norm.apply(
            {"params": {"scale": jnp.ones((2048,), jnp.float32)}}, sand_rows, method=sand_norm.square_read)
        assert sand_req is not None
        with jax.default_matmul_precision("tensorfloat32"), generation.chosen(gemm_epilogue="fused"):
            # No launch stores a row's partial sums of squares beside its product: Rime's element programs
            # state no row sums (`fused_gemm.Summing`), so the norm reads its own.
            fused_res = jax.eval_shape(
                lambda x_in, m_in: projections.squared_product(x_in, m_in, None, sand_req, precision=None),
                sand_rows, sand_w)
            assert fused_res is None
        if supported:
            with (jax.default_matmul_precision("tensorfloat32"),
                  generation.chosen(gemm_epilogue="fused", rms_norm="rime")):
                rime_res = jax.eval_shape(
                    lambda x_in, m_in: projections.squared_product(
                        x_in, m_in, None, sand_req, precision=None),
                    sand_rows, sand_w)
                assert rime_res is None
            with generation.chosen(rms_norm="rime"):
                assert not norm_swiglu.consumes_supplied_total("auto", x_spec, w_spec, jnp.bfloat16)
                assert norm_swiglu.rms_kernel(
                    "auto", x_spec, w_spec, jnp.bfloat16, fp32_statistics=True) == "rime"
            assert norm_swiglu.gated_rms_kernel(
                "rime", x_spec, x_spec, w_spec, jnp.bfloat16, "silu",
                form="gate first, rounded") == "rime"

        sk4 = jax.ShapeDtypeStruct((8, 4, 4), jnp.float32)
        sk12 = jax.ShapeDtypeStruct((8, 12, 12), jnp.float32)
        sk_bad = jax.ShapeDtypeStruct((8, 4, 8), jnp.float32)
        assert norm_swiglu.sinkhorn_kernel("auto", sk_bad, 4) != "rime"
        if supported:
            assert norm_swiglu.sinkhorn_kernel("rime", sk4, 4) == "rime"
            assert norm_swiglu.sinkhorn_kernel("auto", sk12, 4) == "rime"
            narrow_conv = short_conv.ConvCase(
                whole=True, shape=(2, 16, 24), dtype=np.dtype(jnp.bfloat16), out=np.dtype(jnp.bfloat16),
                taps=4, taps_dtype=np.dtype(jnp.float32), parts=((24, None),))
            assert selection.select(short_conv.CONV, narrow_conv).kernel == "rime"
            lanes12 = jax.ShapeDtypeStruct((12, 8, 64), jnp.bfloat16)
            mix12 = jax.ShapeDtypeStruct((8, 12, 12), jnp.float32)
            rate12 = jax.ShapeDtypeStruct((8, 12), jnp.float32)
            tot12 = jax.ShapeDtypeStruct((8, 64), jnp.bfloat16)
            assert norm_swiglu.blend_kernel("rime", lanes12, mix12, rate12, tot12) == "rime"
            bf16_rows = jax.ShapeDtypeStruct((4096 * 8, 96), jnp.bfloat16)
            bf16_tbl = jax.ShapeDtypeStruct((4096, 8), jnp.int32)
            with generation.chosen(routed_sum="rime"):
                assert routed.routed_kernel(bf16_rows, bf16_tbl, output=jnp.bfloat16) == "rime"
                with generation.assumed("sm90"):
                    assert routed.routed_kernel(bf16_rows, bf16_tbl, output=jnp.bfloat16) == "rime"

        state64 = jax.ShapeDtypeStruct((2, 2, 64, 64), jnp.float32)
        if supported:
            with generation.chosen(delta_decode="rime"):
                assert linear.decode_kernel(state64, groups=2, fuses=True) == "rime"
                assert linear.decode_kernel(state64, groups=2, fuses=False) == "rime"
                # A verify's tokens step in Rime's staged launch, its last state kept (`rime_token_plan`).
                assert linear.decode_kernel(state64, groups=2, fuses=True, tokens=4) == "rime"
        else:
            assert linear.decode_kernel(state64, groups=2, fuses=True) == "xla"

    _check_gdn64_model_decode(supported)
    _check_recurrence_step_and_blend(supported, monkeypatch)
    if supported:
        _check_plain_rime_step()


@COMPILES_ON_CPU
def test_delta_decode_rime_per_shard_compiles_with_shard_local_rows():
    """Two-device compile-only CUDA witness for `delta_decode_matrix.per_shard('delta_decode', 'rime')`:
    each of its `DECODED` tokens one launch of `rime.recurrence_step_staged` (one lowering, `kernel_launches`)
    over shard-local rows (`SHARDED_ROWS // 2`), zero cross-device collectives, and zero-spill native
    cubins."""
    if not composites.rime_composites_supported():
        pytest.skip("rime composites require post34+ runtime")

    import delta_decode_matrix
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for
    from sharded import collective_axes

    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import assembled

    shard = delta_decode_matrix.per_shard("delta_decode", "rime")["gated delta net-data"]
    args = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), shard.draw(0))
    placed = Expected(
        (("data", 2),),
        (None, PartitionSpec("data"), PartitionSpec("data")),
        frozenset(),
    )
    lowered = lowered_for(shard.call, args, shard.target, placed)
    launches = [(call, times) for call, times in kernel_launches(lowered)
                if call.kind == "rime" and call.name == "recurrence_step_staged"]
    assert sum(times for _, times in launches) == delta_decode_matrix.DECODED, kernel_launches(lowered)
    rime_steps = [call for call, _ in launches]
    expected_rows = delta_decode_matrix.SHARDED_ROWS // 2
    for call in rime_steps:
        in_types, out_types = call.signature
        assert in_types and out_types, call
        assert all(shape[0] == expected_rows for shape, _ in in_types if len(shape) >= 2), in_types
        assert all(shape[0] == expected_rows for shape, _ in out_types if len(shape) >= 2), out_types
    compiled = lowered.compile()
    mesh = jax.sharding.Mesh(np.asarray(generation.compile_only_gpus(shard.target, 2)), ("data",))
    assert not collective_axes(compiled, mesh), collective_axes(compiled, mesh)
    bins = [b for b in assembled.binaries(compiled) if b.kind == "rime" and "rec_staged" in b.kernel]
    assert bins and all(b.spills == 0 for b in bins), assembled.binaries(compiled)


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


@NATIVE_RIME
@pytest.mark.parametrize("rows", [1, 4])
def test_a_draws_rows_by_a_depth_contiguous_matrix_take_xlas_product_unless_rimes_gemv_is_named(rows):
    """A draw's rows (`moe.inference_exchanges`) by a matrix lying depth-contiguous (`gemm`'s
    `transpose_rhs`), its width no whole tile (2080): XLA's product by default, Rime's decode GEMV reading a
    matrix once a row; named, Rime's decode GEMV (`rime.splitk_gemv`) reads the matrix where it lies, the
    compiled step writing no matrix-sized copy (no pad, no transpose), its value the product's (sm103,
    compile-only; its sums interpreted on a CPU)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.nn import moe
    from dew.nn.kernels import gemm, generation

    width, depth = 2080, 1024

    def step(x, matrix):
        return gemm.gemm(x, matrix, None, transpose_rhs=True, out_dtype=jnp.bfloat16)

    mesh = Mesh(np.array(generation.compile_only_gpus("sm103")), ("data",))
    on_gpu = NamedSharding(mesh, PartitionSpec())
    specs = (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16, sharding=on_gpu),
             jax.ShapeDtypeStruct((width, depth), jnp.bfloat16, sharding=on_gpu))
    with compiling_for("sm103", mesh), moe.inference_exchanges(), generation.routes() as routes:
        default = jax.jit(step).lower(*specs)
    assert ("grouped_matmul", "xla") in {(route.choice.value, route.kernel) for route in routes}
    assert not [call for call in kernel_calls(default) if call.kind == "rime"]
    with (compiling_for("sm103", mesh), moe.inference_exchanges(),
          generation.chosen(grouped_matmul="rime"), generation.routes() as routes):
        lowered = jax.jit(step).lower(*specs)
        compiled = lowered.compile()
    assert ("grouped_matmul", "rime") in {(route.choice.value, route.kernel) for route in routes}
    assert "splitk_gemv" in {call.name for call in kernel_calls(lowered) if call.kind == "rime"}
    # A matrix-sized array the step writes is the matrix copied: padded, transposed or merged.
    (module,) = hlo.compiled_modules(compiled)
    written = [each.name for each in hlo.instructions(module)
               if each.opcode in ("fusion", "copy", "transpose")
               and math.prod(each.proto.shape.dimensions) >= depth * width]
    assert not written, written

    rng = np.random.default_rng(19102)
    # Whole numbers, whose fp32 sums are exact in any order.
    x, matrix = (jnp.asarray(rng.integers(-2, 3, spec.shape), jnp.bfloat16) for spec in specs)
    with (generation.assumed("sm103", interpreted=True), moe.inference_exchanges(),
          generation.chosen(grouped_matmul="rime")):
        got = jax.jit(step)(x, matrix)
    want = jnp.dot(x, matrix.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))


@COMPILES_ON_CPU
@NATIVE_RIME
@pytest.mark.parametrize("transposed", [False, True], ids=["as-stored", "depth-contiguous"])
def test_a_product_named_on_rimes_gemms_runs_its_derivatives_on_rimes_gemms_too(transposed):
    """A bf16 product named on Rime's GEMMs (`Kernels(grouped_matmul="rime")`, a B300 compile-only), its
    matrix as a layer stores it, which a server's dense products read, or lying depth-contiguous: its forward,
    its input gradient, which reads the matrix the other way (`rime.gemm`'s `b_layout`), and its kernel
    gradient (`rime.grouped_tgmm`'s one group) are each Rime's, as its planner takes them, each composite the
    step emits compiled to Rime's kernel and each GEMM handed the matrix as it lies."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import assembled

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
    assert emitted == ["gemm", "gemm", "grouped_tgmm"] and len(natives) == 3, (emitted, natives)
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
@NATIVE_RIME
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
@NATIVE_RIME
def test_a_kernel_gradient_stored_through_an_epilogue_never_runs_rimes_without_it():
    """A kernel gradient stored through an entrywise epilogue (`gemm.gemm_t`'s `epilogue`, a narrowed read's
    widened master: its sums rounded to bf16 in the launch, stored fp32), named on Rime's GEMMs (a B300
    compile-only): Rime's kernel gradient runs no epilogue, so the ordinary product takes it, no
    `rime.grouped_tgmm` in the step, and its value is the epilogue's of the product."""
    from dew.nn.kernels import gemm, generation

    def gradient(x, cotangent):
        return gemm.gemm_t(x, cotangent, None, out_dtype=jnp.float32,
                           epilogue=lambda sums: sums.astype(jnp.bfloat16))

    specs = (jax.ShapeDtypeStruct((384, 512), jnp.bfloat16), jax.ShapeDtypeStruct((384, 768), jnp.bfloat16))
    with (generation.assumed("sm103"), jax.default_device(generation.compile_only_gpus("sm103")[0]),
          generation.chosen(grouped_matmul="rime"), generation.routes() as routes):
        lowered = jax.jit(gradient).lower(*specs)
    assert not [call.name for call in kernel_calls(lowered) if call.kind == "rime"]
    products = [route for route in routes if route.choice is generation.Choice.GROUPED_MATMUL]
    assert products and all(route.kernel != "rime" for route in products), products

    rng = np.random.default_rng(19818)
    x, cotangent = (jnp.asarray(rng.standard_normal(spec.shape) / 8, jnp.bfloat16) for spec in specs)
    got = np.asarray(jax.jit(gradient)(x, cotangent)[0], np.float32)
    want = np.asarray(jnp.asarray(np.asarray(x, np.float64).T @ np.asarray(cotangent, np.float64),
                                  jnp.bfloat16), np.float32)
    assert_rows_near(got, want, "kernel gradient's rounding epilogue", scaled=1e-2)


@COMPILES_ON_CPU
@NATIVE_RIME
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
@NATIVE_RIME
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


def test_a_runtime_lowering_no_rime_composite_keeps_a_products_established_route(monkeypatch):
    """Where the active JAX lowers no `rime.*` composite natively (post31, `rime_composites_supported`
    false), a laid bf16 product's step traced for a B300 keeps the routes it took before Rime's GEMMs, no
    composite in it, and a call naming Rime is refused for the runtime, ahead of any handoff, where it ran
    the composites' decompositions under Rime's name."""
    from dew.nn import programs
    from dew.nn.kernels import generation, selection

    step, specs = _named_step(256, 512, 640)
    with monkeypatch.context() as mp:
        mp.setattr(composites, "rime_composites_supported", lambda: False)
        with generation.assumed("sm103"), generation.routes() as routes:
            traced = jax.jit(step).trace(*specs)
        with (generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"),
              pytest.raises(selection.KernelRefused) as refused):
            jax.jit(step).trace(*specs)
    products = [route for route in routes if route.choice is generation.Choice.GROUPED_MATMUL]
    assert products and not any(route.kernel == "rime" for route in products), products
    assert not any(programs.is_rime_composite(eq) for eq in programs.equations(traced.jaxpr.jaxpr))
    assert refused.value.first.code == "rime_runtime", refused.value


@NATIVE_RIME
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


@NATIVE_RIME
def test_a_rime_named_laid_products_entrywise_prologue_pulls_back_in_the_reverse_passs_role():
    """Row 19325: a laid bf16 product (`transpose_rhs`) whose operand an entrywise prologue (SiLU) formed
    ahead (`gemm`'s `applied`), differentiated under a call naming Rime's GEMMs: the prologue's pullback
    probe (`gemm_route._keeps_launch`, its `_case` and parts trial) asks its input gradient in the reverse
    pass's role (`GroupedCase.derived`, on the reverse options), so the input gradient reading the matrix
    the other way is handed to the ordinary products, where the probe refused it as a primal's."""
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.templates.hooks import Hook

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


@NATIVE_RIME
def test_a_rime_named_vmapped_laid_products_fold_into_rimes_gemms_both_ways():
    """Rows 19502, 19504: a laid bf16 product's step under `vmap` and a call naming Rime's GEMMs: its rows
    folded over one matrix (a dense product, `templates.gemm.batched`) keep the reverse pass's role through
    the fold's redispatch (`GroupedCase.derived`), the input gradient handed to the ordinary products; each
    lane's own matrix folds into a grouped product whose host-known groups hold every row, which Rime's
    grouped GEMM takes (`_routes_every_row`)."""
    from dew.nn.kernels import generation

    step, (x, w, cotangent) = _named_step(384, 512, 768)
    lanes = [jax.ShapeDtypeStruct((2, *each.shape), each.dtype) for each in (x, w, cotangent)]
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"), generation.routes() as routes:
        jax.jit(jax.vmap(step, in_axes=(0, None, 0))).trace(lanes[0], w, lanes[2]).lower()
        jax.jit(jax.vmap(step)).trace(*lanes).lower()
    assert ("grouped_matmul", "rime") in {(route.choice.value, route.kernel) for route in routes}


PACKED_SPANS = ((0, 40, ()), (40, 64, (0,)), (104, 26, ()), (130, 20, (0,)))
"""A packed row of 150 tokens as a forked call's chunk table lays it (`composites.chunked`): documents
starting at tokens 40 and 130, each starting a chunk of its own, a chunk and a tail between them, the row's
first continuing the state it enters with; each chunk's first token, its tokens and the rows starting a
document (its first's alone here)."""

ALIGNED_SPANS = ((0, 64, (40,)), (64, 64, ()), (128, 22, (2,)))
"""`PACKED_SPANS`' documents on the row's own chunks (`rime_delta.chunk_table`): the first chunk's second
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
    cumulative log decay's `dG`, each within float64's rounding of the oracle's over a chunk's sums and the
    carry's; the second takes `dV_new` under the delta rule alone, as Rime's kernel does."""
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
        qv, kv = (jnp.repeat(x, heads // key_heads, axis=2) for x in (q, k))
        forward = functools.partial(_chunked_wy_forward, spans=spans, decay=decay, delta_rule=delta_rule)
        _, v_new, entering, _ = forward(qv, kv, u, w, g, h0)

        def loss(*operands):
            out, _, _, final = forward(*operands)
            return jnp.sum(dout * out) + jnp.sum(dfinal * final)

        wanted = jax.jit(jax.grad(loss, argnums=tuple(range(6))))(qv, kv, u, w, g, h0)
        table, decayed = _packed_table(spans, length), None if decay == "none" else g
        exits, dh0, dv_new = composites.recurrence_chunk_bwd_dq_dh(
            q, k, dout, w if delta_rule else None, decayed, dfinal, table, decay=decay, delta_rule=delta_rule)
        found = composites.recurrence_chunk_bwd_wy_key(
            q, k, v_new, dout, entering, exits, dv_new if delta_rule else None, decayed, table, decay=decay,
            delta_rule=delta_rule)
    pairs = [(dv_new, wanted[2], "dV_new"), (dh0, wanted[5], "dH_0"), (found[0], wanted[0], "dQ"),
             (found[1], wanted[1], "dK"), *([(found[2], wanted[3], "dW")] if delta_rule else []),
             *([(found[-1], wanted[4], "dG")] if decay != "none" else [])]
    for got, want, label in pairs:
        assert_computes_the_oracle(np.asarray(got), np.asarray(want), label, roundings=4 * CHUNK)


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


@NATIVE_RIME
@COMPILES_ON_CPU
@pytest.mark.parametrize("decay", ["none", "per_head", "per_key_dim"])
def test_the_chunked_delta_rules_launches_compile_to_rimes_kernels(decay):
    """The chunked delta rule's forward and backward (`rime_delta.local_rule`) over a packed row's documents
    (`PACKED_SPANS`' first tokens, its chunk table theirs) as a layer hands them over (bf16 queries, keys and
    values, fp32 gates, decays and states, two value heads 64 wide reading one key head), lowered for an
    sm103: each of its six launches compiles to Rime's native kernel, none spilling."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import rime_delta
    from dew.nn.kernels.templates import assembled

    length, key_heads, heads, width = 150, 1, 2, 64
    keys = jax.ShapeDtypeStruct((1, length, key_heads, width), jnp.bfloat16)
    values = jax.ShapeDtypeStruct((1, length, heads, width), jnp.bfloat16)
    gates = jax.ShapeDtypeStruct((1, length, heads), jnp.float32)
    decays = ([] if decay == "none" else
              [jax.ShapeDtypeStruct((1, length, heads, *((width,) if decay == "per_key_dim" else ())),
                                    jnp.float32)])
    state = jax.ShapeDtypeStruct((1, heads, width, width), jnp.float32)

    begins = [first for first, _, starts in PACKED_SPANS if 0 in starts]
    starts = jnp.zeros((1, length), bool).at[0, begins].set(True)

    def trained(q, k, v, beta, h0, *decayed):
        def rule(q, k, v, beta, h0, *decayed):
            g = decayed[0] if decayed else None
            return rime_delta.local_rule(q, k, v, g, beta, h0, starts, scale=width ** -0.5)
        outputs, pulled = jax.vjp(rule, q, k, v, beta, h0, *decayed)
        return pulled(outputs)

    lowered = lowered_for(trained, (keys, keys, values, gates, state, *decays), "sm103")
    names = sorted(call.name for call in kernel_calls(lowered) if call.kind == "rime")
    assert names == sorted(f"recurrence_chunk_{name}" for name in ("wu", "h", "o", "wu_bwd", "bwd_dq_dh",
                                                                    "bwd_wy_key")), names
    native = [each for each in assembled.binaries(lowered.compile()) if each.kind == "rime"]
    assert len(native) == 6 and all(each.spills == 0 for each in native), native


@pytest.mark.parametrize("decay", ["none", "per_head", "per_key_dim"])
def test_the_intra_chunk_solve_decomposes_to_the_inverse_of_each_chunks_unit_lower_gram(decay):
    """`rime.recurrence`'s intra-chunk solve (its decomposition, in float64) gives each chunk's `(I + A)^-1`,
    `A` its strictly lower decayed Gram `A[r, c] = beta_r sum_d k_rd k_cd 2^(g_rd - g_cd)` (a head's decay
    alike over its keys), as Rime's kernel stores it, within float64's rounding of NumPy's inverse of it (its
    earlier decomposition returned `A` itself)."""
    rng = np.random.default_rng(19611)
    bh, chunk, nchunks, dk, dv = 2, 4, 3, 5, 6
    keys = rng.standard_normal((bh, nchunks, chunk, dk)) / 2
    steps = -rng.uniform(0.05, 0.5, (bh, nchunks, chunk, *((dk,) if decay == "per_key_dim" else ())))
    g = np.cumsum(steps, axis=2)
    beta = rng.uniform(0.1, 0.9, (bh, nchunks, chunk))
    exponents = (np.zeros((bh, nchunks, chunk, 1)) if decay == "none"
                 else g[..., None] if decay == "per_head" else g)
    want = np.empty((bh, nchunks, chunk, chunk))
    for b in range(bh):
        for c in range(nchunks):
            gram = np.zeros((chunk, chunk))
            for r in range(chunk):
                for s in range(r):
                    gram[r, s] = beta[b, c, r] * np.sum(
                        keys[b, c, r] * keys[b, c, s] * np.exp2(exponents[b, c, r] - exponents[b, c, s]))
            want[b, c] = np.linalg.inv(np.eye(chunk) + gram)
    with jax.enable_x64(new_val=True):
        found = composites.recurrence(
            jnp.asarray(keys.reshape(bh, nchunks * chunk, dk)), jnp.zeros((bh, nchunks * chunk, dv)),
            jnp.asarray(g if decay != "none" else np.zeros((bh, nchunks, chunk))), jnp.asarray(beta),
            stage="intra_chunk_solve", decay=decay, delta_rule=True, chunk_size=chunk)
        assert_computes_the_oracle(np.asarray(found), want, "(I + A)^-1", roundings=64)


def _surface_f64(q, k, v, *, scale, mask, seen=None, sinks=None, bias=None, fill=None, drop=None):
    """`rime.attention`'s forward in float64 over bshd `[B, S, H, D]` arrays: the normalized output and the
    base-2 log-sum-exp `[B, Hq, Sq]`, a key seen where the static mask and `seen` `[B, Sq, Skv]` both pass,
    `sinks` `[Hq]` a logit of no value each query head adds; `bias` `[B, H, Sq, Skv]` added to each logit, a
    hidden key's logit `fill` where given, and `drop`'s weights `[B, H, Sq, Skv]` on the probabilities within
    their product with the values alone."""
    q, k, v = (np.asarray(each, np.float64) for each in (q, k, v))
    group = q.shape[2] // k.shape[2]
    k, v = np.repeat(k, group, axis=2), np.repeat(v, group, axis=2)
    scores = np.einsum("bqhd,bkhd->bhqk", q, k) * scale
    scores = scores + (0.0 if bias is None else np.asarray(bias, np.float64))
    sq, skv = q.shape[1], k.shape[1]
    visible = np.ones((1, 1, sq, skv), bool)
    if mask == "causal":
        visible = np.arange(skv)[None, None, None, :] <= np.arange(sq)[None, None, :, None]
    if seen is not None:
        visible = visible & np.asarray(seen)[:, None]
    scores = np.where(visible, scores, -np.inf if fill is None else fill)
    peak = scores.max(axis=-1)
    if sinks is not None:
        peak = np.maximum(peak, np.asarray(sinks, np.float64)[None, :, None])
    shift = np.where(np.isfinite(peak), peak, 0.0)
    weights = np.exp(scores - shift[..., None])
    total = weights.sum(axis=-1) + (0.0 if sinks is None else np.exp(
        np.asarray(sinks, np.float64)[None, :, None] - shift))
    held = np.where(total > 0, total, 1.0).transpose(0, 2, 1)[..., None]
    out = np.einsum("bhqk,bkhd->bqhd", weights * (1.0 if drop is None else np.asarray(drop)), v) / held
    lse = np.where(total > 0, (shift + np.log(np.where(total > 0, total, 1.0))) / math.log(2), -np.inf)
    return out, lse


def _drawn_spans(rng: np.random.Generator, batch: int, queries: int, keys: int):
    """Two key runs a query, document ids and packed key bits, and what each query sees of the keys under
    them all (`[B, Sq, Skv]`); a query seeing no key among them."""
    start = rng.integers(0, keys, (batch, queries, 2))
    end = np.minimum(start + rng.integers(0, keys // 2, (batch, queries, 2)), keys)
    query_ids, key_ids = rng.integers(0, 3, (batch, queries)), rng.integers(0, 3, (batch, keys))
    bits = rng.random((batch, queries, keys)) < 0.8
    start[0, 0], end[0, 0] = 0, 0  # no run: the first query sees no key
    seen = np.zeros((batch, queries, keys), bool)
    for run in range(2):
        seen |= (np.arange(keys) >= start[..., run, None]) & (np.arange(keys) < end[..., run, None])
    seen &= query_ids[:, :, None] == key_ids[:, None, :]
    seen &= bits
    words = -(-keys // 32)
    padded = np.zeros((batch, queries, words * 32), bool)
    padded[..., :keys] = bits
    packed = (padded.reshape(batch, queries, words, 32).astype(np.int64) << np.arange(32)).sum(-1)
    packed = packed.astype(np.uint32).view(np.int32).transpose(0, 2, 1)
    spans = composites.Spans(*(jnp.asarray(each, jnp.int32) for each in (start, end, query_ids, key_ids)),
                             bits=jnp.asarray(packed))
    return spans, seen


class _SurfaceCall(NamedTuple):
    """One drawn `rime.attention` call the route witness holds (`_surface_call`): a GQA call's bshd operands,
    a head's sinks, each query's two key runs with document ids and packed key bits (`_drawn_spans`) and what
    they let it see, its scale, and the cotangents of its output and its log-sum-exp."""

    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    sinks: np.ndarray
    spans: composites.Spans
    seen: np.ndarray
    scale: float
    dout: jax.Array
    dlse: jax.Array

    def __call__(self, *operands, **given):
        return composites.attention_surface(*map(jnp.asarray, operands), scale=self.scale, **given)

    def backward(self, q, k, v, dout, out, lse, tail, *, dlse=None, carried=None, dq_only=False,
                 products=False, **given):
        """The launch's reverse as its caller runs it: `D` from the output, or from its keys' weights where
        `products` (`attention_surface_delta`), then the backward from it; `(gradients, D)`."""
        (delta,) = composites.attention_surface_delta(q, k, v, dout, out, lse, tail, scale=self.scale,
                                                     dlse=dlse, carried=carried, products=products, **given)
        return composites.attention_surface_backward(q, k, v, dout, lse, tail, delta, scale=self.scale,
                                                     dq_only=dq_only, **given), delta


def _surface_call(rng: np.random.Generator) -> _SurfaceCall:
    batch, queries, keys, heads, kv_heads, width = 2, 12, 40, 4, 2, 16
    q, k, v = (rng.standard_normal(shape).astype(np.float32) for shape in (
        (batch, queries, heads, width), (batch, keys, kv_heads, width), (batch, keys, kv_heads, width)))
    sinks = rng.standard_normal((heads,)).astype(np.float32)
    spans, seen = _drawn_spans(rng, batch, queries, keys)
    dout = jnp.asarray(rng.standard_normal((batch, queries, heads, width)), jnp.float32)
    dlse = jnp.asarray(rng.standard_normal((batch, heads, queries)), jnp.float32)
    return _SurfaceCall(q, k, v, sinks, spans, seen, width ** -0.5, dout, dlse)


def _near(got, want, label: str, *, statistics: bool = False) -> None:
    """A composite's f32 result held to its truth (`assert_rows_near`, each row of its last axis within 2e-5
    of its magnitude, each entry of `statistics`, a log-sum-exp's, of its own), a log-sum-exp's minus
    infinities exactly where the truth's are."""
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    assert np.array_equal(np.isneginf(got), np.isneginf(want)), label
    width = 1 if statistics else max(want.shape[-1:], default=1)
    got, want = (np.where(np.isneginf(want), 0.0, each).reshape(-1, width) for each in (got, want))
    assert_rows_near(got, want, label, scaled=2e-5)


def _surface_forward_holds(call: _SurfaceCall) -> composites.Carried:
    """The forward against float64 under spans and with a head's sinks, a query seeing no key its output
    zeros; a call over the later keys started from the earlier keys' state the call over every key, whose
    state it returns."""
    q, k, v, half = call.q, call.k, call.v, call.k.shape[1] // 2
    for label, (out, lse, _), (want, want_lse) in (
            ("spans", call(q, k, v, mask="causal", spans=call.spans),
             _surface_f64(q, k, v, scale=call.scale, mask="causal", seen=call.seen)),
            ("sinks", call(q, k, v, sinks=call.sinks),
             _surface_f64(q, k, v, scale=call.scale, mask="full", sinks=call.sinks))):
        assert out.dtype == lse.dtype == jnp.float32
        _near(out, want, f"{label} output")
        _near(lse, want_lse, f"{label} log-sum-exp", statistics=True)
    assert not call.seen[0, 0].any() and np.all(np.asarray(call(q, k, v, spans=call.spans)[0])[0, 0] == 0)
    whole, whole_lse, _ = call(q, k, v)
    early, early_lse, _ = call(q, k[:, :half], v[:, :half])
    carried = composites.Carried(early_lse / composites.attention.LOG2E, jnp.ones_like(early_lse), early)
    late, late_lse, _ = call(q, k[:, half:], v[:, half:], carried=carried)
    _near(late, whole, "carried output")
    _near(late_lse, whole_lse, "carried log-sum-exp", statistics=True)
    return carried


def _surface_backward_holds(call: _SurfaceCall) -> None:
    """The backward the forward's gradient under spans, the values' in the keys' where they are the keys'
    leading columns, and the queries' alone where asked."""
    q, k, v, width = call.q, call.k, call.v, call.q.shape[-1]
    for values, given in ((v, {"mask": "causal", "spans": call.spans}), (None, {"value_dim": width // 2})):
        cotangent = call.dout if values is not None else call.dout[..., :width // 2]
        operands = (q, k) if values is None else (q, k, values)
        out, lse, tail = call(*operands, **given)
        _, pull = jax.vjp(lambda *each, given=given: call(*each, **given)[0], *map(jnp.asarray, operands))
        got, _ = call.backward(*map(jnp.asarray, (q, k)), None if values is None else jnp.asarray(values),
                               cotangent, out, lse, tail, **given)
        for each, expected in zip(got, pull(cotangent), strict=True):
            assert each.dtype == jnp.float32
            _near(each, expected, f"gradient, {sorted(given)}")
    whole, whole_lse, whole_tail = call(q, k, v)
    (dq,), _ = call.backward(*map(jnp.asarray, (q, k, v)), call.dout, whole, whole_lse, whole_tail,
                             dq_only=True)
    _, pull = jax.vjp(lambda each: call(each, k, v)[0], jnp.asarray(q))
    _near(dq, pull(call.dout)[0], "the queries' gradient alone")


def _surface_bias_holds(call: _SurfaceCall, rng: np.random.Generator) -> None:
    """Each bias form added to the capped logits, its terms' gradients after the operands'; a hidden key's
    fill far below a logit, the first query's every key hidden: its row's total in the log-sum-exp's tail."""
    q, k, v = call.q, call.k, call.v
    batch, queries, heads = q.shape[:3]
    keys = k.shape[1]
    band, origins = rng.standard_normal((batch, 1, queries, 8)), rng.integers(-4, keys, (batch, queries))
    column = np.arange(keys)[None, None, :] - origins[:, :, None]
    banded = np.where((column >= 0) & (column < 8),
                      np.take_along_axis(band[:, 0], np.clip(column, 0, 7), axis=-1), 0.0)[:, None]
    rows_bias, columns_bias = rng.standard_normal((batch, heads, queries)), rng.standard_normal((1, 1, keys))
    forms = {"key": ((rng.standard_normal((batch, 1, keys)),), None),
             "dense": ((rng.standard_normal((1, heads, queries, keys)),), None),
             "separable": ((rows_bias, np.broadcast_to(columns_bias, (batch, heads, keys))), None),
             "band": ((band,), origins)}
    for form, (terms, at) in forms.items():
        bias = composites.Bias(form, tuple(jnp.asarray(term, jnp.float32) for term in terms),
                               None if at is None else jnp.asarray(at, jnp.int32))
        added = {"key": lambda t: t[0][:, :, None, :], "dense": lambda t: t[0],
                 "separable": lambda t: t[0][..., :, None] + t[1][..., None, :],
                 "band": lambda t: banded}[form]
        given = {"mask": "causal", "spans": call.spans, "fill": -1e9}
        out, lse, tail = call(q, k, v, bias=bias, **given)
        want, want_lse = _surface_f64(q, k, v, scale=call.scale, mask="causal", seen=call.seen,
                                      bias=added(terms), fill=-1e9)
        _near(out, want, f"{form} bias output")
        _near(lse, want_lse, f"{form} bias log-sum-exp", statistics=True)

        def biased(qi, ki, vi, *each, bias=bias, given=given):
            return call(qi, ki, vi, bias=bias._replace(terms=each), **given)[0]

        _, pull = jax.vjp(biased, *map(jnp.asarray, (q, k, v)), *bias.terms)
        got, _ = call.backward(*map(jnp.asarray, (q, k, v)), call.dout, out, lse, tail, bias=bias, **given)
        for each, expected in zip(got, pull(call.dout), strict=True):
            _near(each, expected, f"{form} bias gradient")


def _surface_dropout_holds(call: _SurfaceCall) -> None:
    """Dropout at the call's global places, its draw `Dropping`'s (Dew's and Rime's one hash), the
    log-sum-exp undropped; a cotangent of the log-sum-exp beside the output's pulled back through `D`."""
    q, k, v = call.q, call.k, call.v
    batch, queries, heads = q.shape[:3]
    dropping = composites.Dropping(0.25, jnp.asarray([7, 11], jnp.uint32), jnp.arange(batch) + 3,
                                   jnp.arange(heads) + 5, jnp.arange(queries) + 40)
    drop = np.asarray(dropping.weights(queries, jnp.arange(k.shape[1], dtype=jnp.int32)))
    assert 0 < np.mean(drop == 0) < 0.5
    out, lse, tail = call(q, k, v, mask="causal", dropout=dropping)
    want, want_lse = _surface_f64(q, k, v, scale=call.scale, mask="causal", drop=drop)
    _near(out, want, "dropped output")
    _near(lse, want_lse, "dropped log-sum-exp", statistics=True)
    _, pull = jax.vjp(lambda *each: call(*each, mask="causal", dropout=dropping)[:2],
                      *map(jnp.asarray, (q, k, v)))
    got, _ = call.backward(*map(jnp.asarray, (q, k, v)), call.dout, out, lse, tail, mask="causal",
                           dropout=dropping, dlse=call.dlse)
    for each, expected in zip(got, pull((call.dout, call.dlse)), strict=True):
        _near(each, expected, "dropped gradient")


def _surface_initial_holds(call: _SurfaceCall, carried: composites.Carried) -> None:
    """A call started from sinks or a carried state: the launch's backward from its log-sum-exp, which holds
    their mass, and their own gradients stated outside it from its rows' statistics."""
    half = call.k.shape[1] // 2
    q, late_k, late_v = jnp.asarray(call.q), jnp.asarray(call.k[:, half:]), jnp.asarray(call.v[:, half:])
    for start in ({"sinks": jnp.asarray(call.sinks)}, {"carried": carried}):
        (named, given), = start.items()
        out, lse, tail = call(q, late_k, late_v, **start)
        _, pull = jax.vjp(lambda qi, ki, vi, state, named=named: call(qi, ki, vi, **{named: state})[:2], q,
                          late_k, late_v, given)
        expected = pull((call.dout, call.dlse))
        # A sink's `D` from its keys' weights, as the route forms it (`attention_rime._attend_backward`).
        got, delta = call.backward(q, late_k, late_v, call.dout, out, lse, tail, dlse=call.dlse,
                                   carried=given if named == "carried" else None, products=named == "sinks")
        stated = composites.initial_gradients(call.dout, delta, lse, tail, **start)
        for each, want in zip((*got, *stated), (*expected[:3], *jax.tree.leaves(expected[3])), strict=True):
            _near(each, want, f"{named} gradient")


def _surface_walk_holds(call: _SurfaceCall) -> None:
    """Its arithmetic walks the keys a block at a time: compiled forward and backward at 4096 keys, it holds
    no more of the scores than a block's, where the call's whole would be eight times more than it holds."""
    long = jax.ShapeDtypeStruct((1, 4096, 2, 64), jnp.float32)
    stats = jax.ShapeDtypeStruct((1, 2, 4096), jnp.float32)
    whole_scores = 4 * 2 * 4096 * 4096

    def backward(*each):
        return call.backward(*each, mask="causal")

    for walked, given in ((lambda *each: call(*each, mask="causal"), (long,) * 3),
                          (backward, (long,) * 5 + (stats, stats))):
        held = jax.jit(walked).lower(*given).compile().memory_analysis().temp_size_in_bytes
        assert held < whole_scores // 8, (held, whole_scores)


def test_rimes_attention_surface_holds_its_meaning_forward_and_backward():
    """`composites.attention_surface` as XLA runs it (its decomposition, the meaning Rime's launch holds to)
    against float64 (check 1), and its backward against the forward's gradient: a GQA call over bshd operands
    under a causal mask and each query's two key runs, document ids and packed key bits, its output f32 and
    its log-sum-exp base 2, a query seeing no key its output zeros and its log-sum-exp minus infinity; with
    sinks a head, each a logit of no value; a call over a sequence's later keys started from its earlier
    keys' softmax state (`Carried`) the call over every key (`_surface_forward_holds`); the queries' gradient
    alone where asked, the values' in the keys' where they are the keys' leading columns
    (`_surface_backward_holds`); each bias form and a hidden key's fill (`_surface_bias_holds`); dropout at
    global places, a log-sum-exp's cotangent pulled back beside the output's (`_surface_dropout_holds`); a
    call started from sinks or a carried state (`_surface_initial_holds`); and its walk over key blocks'
    compiled memory (`_surface_walk_holds`)."""
    call = _surface_call(np.random.default_rng(1950))
    carried = _surface_forward_holds(call)
    _surface_backward_holds(call)
    _surface_bias_holds(call, np.random.default_rng(1951))
    _surface_dropout_holds(call)
    _surface_initial_holds(call, carried)
    _surface_walk_holds(call)


@NATIVE_RIME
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

    from dew.nn.kernels import recurrence
    from dew.nn.kernels.templates import assembled

    def staged(calls) -> list:
        return [call.signature for call in calls
                if call.kind == "rime" and call.name == "recurrence_step_staged"]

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
        ((reads, writes),) = staged(calls)
        assert ((rows, count, channels), "bf16") in reads, reads
        assert state in {shape for shape, _ in writes}, writes
        assert not [each for each in calls if each.kind == "mosaic_gpu"], calls
        compiled = lowered.compile()
        native = [each for each in assembled.binaries(compiled)
                  if each.kind == "rime" and "rec_staged" in each.kernel]
        assert native and all(each.spills == 0 for each in native), native
        assert len(launched := launches(compiled)) == 1, launched

    for outputs in (True, False):
        def kept(o, outputs=outputs):
            return recurrence.steps(hooks, o, dtype=jnp.bfloat16, last=True, outputs=outputs)

        lowered = lowered_for(kept, (call,), "sm103")
        calls = kernel_calls(lowered)
        ((reads, writes),) = staged(calls)
        assert token.state.shape in {shape for shape, _ in writes}, writes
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
    assert staged(kernel_calls(lowered)), kernel_calls(lowered)
    assert len(launched := launches(lowered.compile())) == 1, launched


@NATIVE_RIME
@COMPILES_ON_CPU
def test_a_decode_token_between_its_layers_conv_and_norm_steps_on_rime_whatever_its_states_dtype():
    """A gated delta net's decode token between its own conv and norm (`linear.decode_step` under `STEP`),
    lowered for an sm103 over two rows of two value heads 128 wide: in Rime's staged step of the one token
    (`recurrence.rime_token_plan`), its gates formed in its launch, whatever its state's dtype (row 19765:
    `rime.recurrence_step` took an fp32 state's gates formed in launches of their own), compiled to its
    native kernel; never in the template's step (`templates.recurrence.step`). Mixed streams step in the
    value's and state's working dtype, fp32, the output in the value's dtype: bf16 queries and keys beside
    fp32 values, which the selector priced from the values alone and the staged step then refused, and fp32
    queries and keys beside bf16 values."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import assembled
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
        assert native and all(each.spills == 0 for each in native), native


def test_a_diagonal_walk_plans_its_spans_on_the_devices_own_multiprocessors():
    """An H100 of 114 multiprocessors (a PCIe part's), not the catalog H100's 132 (row 19951): the diagonal
    walk's arguments to Rime carry the device's multiprocessors (`rows_dispatch.target_facts`), so the span
    Dew plans (`rows_dispatch.diagonal_span`) is the one Rime's layout derives on the device, filling its
    multiprocessors, another than the catalog part's at this shape; and Rime's planner at the device's facts
    (`composites.common.declined`, as XLA's lowering plans the composite there) admits the walk carrying
    it."""
    from dew._rime import rows_dispatch
    from dew._rime.composites import common, walks
    from dew.nn.kernels import diagonal, generation

    rows, length, channels = 1, 65536, 256
    case = diagonal.DiagonalCase(varying=False, shape=(rows, length, channels), dtype=jnp.dtype(jnp.bfloat16),
                                 gate_dtype=jnp.dtype(jnp.float32), group=1, starts=False)
    operands = (jax.ShapeDtypeStruct((rows, length, channels), jnp.bfloat16),
                jax.ShapeDtypeStruct((rows, length, channels), jnp.float32),
                jax.ShapeDtypeStruct((rows, channels), jnp.float32))
    with generation.assumed(generation.gpu_target("sm90").replace(multiprocessors=114)):
        walk = case.walk("sm_90a")
        assert walk is not None and walk[1] == 114, walk
        device = rows_dispatch.diagonal_span(*walk)
        catalog = rows_dispatch.diagonal_span(walk[0], 0, *walk[2:])
        assert device != catalog, (device, catalog)
        launch = functools.partial(walks.diagonal_scan, span_tokens=device)
        assert common.declined("sm_90a", launch, *operands) is None
