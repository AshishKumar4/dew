"""Attention algebra boundary (`attention_algebra`): portable hooked backward, far resumed states,
finished-slice merge derivatives across orders, hoisted backward row stats, and per-row fold retention."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import as_written, products_held
from reference_error import as_given, assert_as_exact
from test_attention_template import CASES
from test_attention_triton import HOOK_KINDS, SCORE_HOOKS, TEMPLATE_FORMS, check_backward, check_backward_each

from dew.nn.kernels import tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
    attention_portable,
    attention_triton,
)

pytestmark = pytest.mark.usefixtures("interpreted_as_an_a100")

TILES = (
    attention_triton.Tiles(32, 32, 4, 2),
    attention_triton.Tiles(64, 32, 4, 2),
    attention_triton.Tiles(32, 64, 4, 2),
)
LARGEST = float(np.finfo(np.float32).max)
DERIVATIVE_SEEDS, ALONG_SEEDS, SECOND_ORDER_SEEDS = 256, 512, 256


@pytest.mark.parametrize("names", [HOOK_KINDS, SCORE_HOOKS["resumed"]], ids=["kinds", "resumed"])
def test_the_plain_jax_backward_is_on_par_under_every_score_hook(names):
    """Portable backward under every score hook kind at once (`HOOK_KINDS`) and a resumed state, plus
    `softcap-sinks-alibi` in default & accurate."""
    check_backward(CASES["causal-documents-window"], names, jnp.bfloat16, TILES[1], natural=False,
                   accurate=False, mainloop="portable")
    if names == HOOK_KINDS:
        check_backward_each(CASES["causal-documents-window"], SCORE_HOOKS["softcap-sinks-alibi"],
                            jnp.float32, ((TILES[1], None),), mainloop="portable", forms=TEMPLATE_FORMS)


def test_a_fast_walks_maximum_lags_a_tile_by_up_to_its_threshold():
    """A fast form's step keeps its row's maximum where a tile passes it by `algebra.LAG` binades or less, its
    sums rescaled by exactly one (no pass over them, `Taken.moves`), and takes the tile's past that
    (FlashAttention 4's rescale threshold); the walk's Check 1 is the interpreted forwards'."""
    rows, keys, width = 2, 8, 4
    spec = algebra.Forward("full", keys, ids=False, scale=0.5, natural=False)
    assert spec.base2 and spec.lag == algebra.LAG
    # Folded logits (the walk's exponent units, as a mainloop hands them with no raw products) passing the
    # row's maximum by less than the lag in the first row and by more in the second.
    logits = jnp.zeros((rows, keys), jnp.float32).at[0, 3].set(algebra.LAG - 1).at[1, 5].set(algebra.LAG + 4)
    values = jax.random.normal(jax.random.key(0), (keys, width), jnp.float32)
    coords = algebra.Coords(jnp.arange(rows)[:, None], jnp.arange(keys)[None, :])
    operand = algebra.Operand(values.shape, values.dtype, lambda: values)
    acc, peak, total = jnp.ones((rows, width), jnp.float32), jnp.zeros((rows,)), jnp.ones((rows,))

    def dot(a, b):
        return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)

    state = algebra.plain_step(spec, algebra.Partial(acc, peak, total),
                               algebra.Keys(coords, logits, operand, dot))
    np.testing.assert_array_equal(np.asarray(state.m), [0.0, algebra.LAG + 4])


def test_a_resumed_state_carried_far_is_as_exact_as_the_references():
    """Resumed state carried 40-87 nats across both Triton and portable in default and natural forms."""
    from generation_support import interprets

    spans = template.spans(1, 1, 4)

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 4)
        distance = jax.random.uniform(streams[0], (4, 1, 1, 1), jnp.float32, 40.0, 87.0)
        size = jnp.exp2(jnp.round(jax.random.uniform(streams[1], (4, 1, 1), jnp.float32, 60.0, 100.0)))
        acc = jax.random.normal(streams[2], (4, 1, 1, 8), jnp.float32) * size[..., None]
        return distance, jax.random.normal(streams[3], (4, 1, 1, 8), jnp.float32), acc

    def state(acc):
        return template.Hooks(initial=template.Initial(jnp.zeros((4, 1, 1)), jnp.ones((4, 1, 1)), acc))

    def ours(distance, value, acc):
        outputs = {}
        for tag, nat in (("default", False), ("natural", True)):
            with tuning.pinned({attention_triton.TritonForward: TILES[0]}):
                outputs[f"triton-{tag}"] = attention_triton.forward(
                    distance, jnp.ones_like(distance), value, spans, state(acc), scale=1.0,
                    natural=nat, interpret=interprets())
            outputs[f"portable-{tag}"] = attention_portable.xla_mainloop(
                attention_portable.Tiles(32, 32, attention_triton.BLOCK), distance, jnp.ones_like(distance),
                value, spans, state(acc), scale=1.0, natural=nat)
        return outputs

    keys = ("triton-default", "portable-default", "triton-natural", "portable-natural")
    assert_as_exact(
        jax.jit(ours),
        jax.jit(lambda d, v, a: dict.fromkeys(
            keys, template.reference(d, jnp.ones_like(d), v, spans, state(a), scale=1.0))),
        draw, "resumed state carried far", seeds=8)


def _finished_merged_output(outputs, maxima, totals):
    spec = algebra.finished_form(algebra.Forward("full", 3, ids=False, scale=1.0, natural=True))
    states = [algebra.slice_state(spec, jnp.full((1, 1), outputs[i], jnp.float32),
                                  jnp.full((1,), maxima[i], jnp.float32),
                                  jnp.full((1,), totals[i], jnp.float32)) for i in range(len(outputs))]
    stacked = algebra.Partial(*(jnp.stack(p) for p in zip(*(s[:3] for s in states), strict=True)))
    return algebra.finish(spec, algebra.finished_merged(spec, stacked, axis=0), initial=True,
                          normalized=True)[0]


def _reaches_subnormals(draw):
    draw.reaches_subnormals = True
    return draw


def _scaled_masses(totals, *others):
    exponent = jnp.frexp(jnp.max(totals))[1]
    return tuple(jnp.ldexp(x, -exponent) for x in (totals, *others))


def _op_by_op(fn):
    from jax.core import eval_jaxpr

    traced = {}

    def run(*inputs):
        leaves, treedef = jax.tree.flatten(inputs)
        key = (treedef, tuple((np.shape(x), jnp.result_type(x)) for x in leaves))
        if key not in traced:
            closed, shapes = jax.make_jaxpr(fn, return_shape=True)(*inputs)
            traced[key] = (closed.jaxpr, closed.consts, jax.tree.structure(shapes))
        jaxpr, consts, out_tree = traced[key]
        return jax.tree.unflatten(out_tree, eval_jaxpr(jaxpr, consts, *leaves))

    return run


def _on_par_jitted_and_op_by_op(ours, reference, draw, label: str, *, seeds: int) -> None:
    reaches = getattr(draw, "reaches_subnormals", False)
    jitted = jax.jit(ours)
    written = _op_by_op(ours) if reaches else jax.jit(products_held(ours), compiler_options=as_written())
    ref = (_op_by_op(reference) if reaches
           else jax.jit(products_held(reference), compiler_options=as_written()))
    assert_as_exact(
        as_given(lambda *xs: {"jitted": jitted(*xs), "as written": written(*xs)}),
        as_given(lambda *xs: dict.fromkeys(("jitted", "as written"), ref(*xs))),
        draw, label, seeds=seeds,
        truth_fn=lambda *xs: dict.fromkeys(("jitted", "as written"), reference(*xs)))


def _opposite_near_largest(seed):
    streams = jax.random.split(jax.random.key(seed), 3)
    sizes = LARGEST * (1 - 0.5 * jax.random.uniform(streams[0], (2,), jnp.float32))
    return (sizes * jnp.asarray([1.0, -1.0], jnp.float32)).astype(jnp.float32), (
        1 + 3 * jax.random.uniform(streams[1], (2,), jnp.float32))


def _masses_past_fp32s_largest(seed):
    streams = jax.random.split(jax.random.key(seed), 2)
    totals = 2.0 ** 124 * (1 + 0.5 * jax.random.uniform(streams[0], (16,), jnp.float32))
    outputs = jnp.asarray([1.0, 2.0] * 8, jnp.float32) * (1 + 0.25 * jax.random.uniform(streams[1], (16,)))
    return outputs.astype(jnp.float32), totals


def _subunit_masses_under_large_outputs(seed):
    streams = jax.random.split(jax.random.key(seed), 2)
    sizes = 2.0 ** 120 * (1 + 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32))
    totals = 2.0 ** -20 * (1 + 0.25 * jax.random.uniform(streams[1], (2,), jnp.float32))
    return (sizes * jnp.asarray([1.0, -1.0], jnp.float32)).astype(jnp.float32), totals


def _opposite_over_unequal_outputs(seed):
    streams = jax.random.split(jax.random.key(seed), 2)
    sizes = LARGEST * (1 - 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32))
    totals = jnp.asarray([1.0, 0.25], jnp.float32) * (1 + 0.25 * jax.random.uniform(streams[1], (2,)))
    return ((sizes * jnp.asarray([1.0, -1.0], jnp.float32)).astype(jnp.float32),
            totals.astype(jnp.float32), jnp.linspace(1.0, 2.0, 2, dtype=jnp.float32))


def test_finished_merge_primal_and_first_order_derivatives():
    """`algebra.finished_merged`: reverse grad wrt denominators beside outputs near the largest, forward jvp
    wrt denominators (masses past the largest, large coefficients) and outputs, each finite and on par."""
    for draw in (_opposite_near_largest,):
        _on_par_jitted_and_op_by_op(
            lambda o, t: jax.grad(lambda e: _finished_merged_output(o, jnp.zeros_like(t), e).sum())(t),
            lambda o, t: o / jnp.sum(t) - jnp.sum(t / jnp.sum(t) * o) / jnp.sum(t),
            draw, f"merge grad {draw.__name__}", seeds=DERIVATIVE_SEEDS)

    for draw in (_masses_past_fp32s_largest, _subunit_masses_under_large_outputs):
        def ref_along(o, t):
            shares, dirs = _scaled_masses(t, t * (0.125 * (jnp.arange(t.shape[0]) % 2 == 0)))
            out = jnp.sum(shares * o) / jnp.sum(shares)
            return ((jnp.sum(dirs * o) - out * jnp.sum(dirs)) / jnp.sum(shares))[None, None]

        _on_par_jitted_and_op_by_op(
            lambda o, t: jax.jvp(lambda e: _finished_merged_output(o, jnp.zeros_like(t), e),
                                 (t,), (t * (0.125 * (jnp.arange(t.shape[0]) % 2 == 0)),))[1],
            ref_along, draw, f"merge jvp masses {draw.__name__}", seeds=ALONG_SEEDS)

    for draw in (_opposite_over_unequal_outputs,):
        _on_par_jitted_and_op_by_op(
            lambda o, t, d: jax.jvp(
                lambda e: _finished_merged_output(e, jnp.zeros_like(t), t), (o,), (d,))[1],
            lambda o, t, d: (jnp.sum(t * d) / jnp.sum(t))[None, None],
            draw, f"merge jvp outputs {draw.__name__}", seeds=ALONG_SEEDS)


def test_finished_merge_second_order_derivatives():
    """Second-order merge derivatives: mixed jvp(jvp), mixed jvp(grad), forward-over-reverse, and
    reverse-over-reverse across zero-gap, zero-mass, and subnormal-gap edges."""
    @_reaches_subnormals
    def draw_sub_gap(seed):
        streams = jax.random.split(jax.random.key(seed), 4)
        totals = 1 + 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32)
        outputs = jnp.zeros(2, jnp.float32).at[1].set(2.0 ** -130 * (1 + jax.random.uniform(streams[1], ())))
        masses = jnp.zeros(2, jnp.float32).at[0].set(1 + jax.random.uniform(streams[2], ()))
        along = jnp.zeros(2, jnp.float32).at[1].set(1 + jax.random.uniform(streams[3], ()))
        return outputs, totals.astype(jnp.float32), masses, along

    def ours_mixed(o, t, m, a):
        def merged(o_, w_):
            return _finished_merged_output(o_, jnp.zeros_like(w_), w_)

        m_o = jax.jvp(lambda o_: jax.jvp(lambda w_: merged(o_, w_), (t,), (m,))[1], (o,), (a,))[1]
        o_m = jax.jvp(lambda w_: jax.jvp(lambda o_: merged(o_, w_), (o,), (a,))[1], (t,), (m,))[1]
        return jnp.stack([m_o, o_m]).reshape(1, 2)

    def ref_mixed(o, t, m, a):
        shares, moved = _scaled_masses(t, m)
        sec = jnp.sum(moved * (a - jnp.sum(shares * a) / jnp.sum(shares))) / jnp.sum(shares)
        return jnp.stack([sec, sec]).reshape(1, 2)

    _on_par_jitted_and_op_by_op(ours_mixed, ref_mixed, draw_sub_gap,
                                "merge mixed second subnormal gap", seeds=SECOND_ORDER_SEEDS)

    def draw_zero_gap(seed):
        s = jax.random.split(jax.random.key(seed), 5)
        return (jnp.full(2, jax.random.uniform(s[1], (), jnp.float32, -1.0, 1.0)),
                1 + 0.25 * jax.random.uniform(s[0], (2,), jnp.float32),
                jax.random.normal(s[2], (2,)), jax.random.normal(s[3], (2,)), jax.random.normal(s[4], ()))

    def draw_zero_mass(seed):
        s = jax.random.split(jax.random.key(seed), 5)
        return (jax.random.uniform(s[1], (2,), jnp.float32, -1.0, 1.0),
                jnp.zeros(2, jnp.float32).at[0].set(1 + 0.25 * jax.random.uniform(s[0], ())),
                jax.random.normal(s[2], (2,)), jax.random.normal(s[3], (2,)), jax.random.normal(s[4], ()))

    for order, draw in (("mixed", draw_zero_gap), ("forward over reverse", draw_zero_mass),
                        ("reverse over reverse", draw_zero_gap)):
        def ours_grad(o, t, ao, am, c, ord_name=order):
            def grad_w(o_, w_):
                return jax.grad(lambda e: c * _finished_merged_output(o_, jnp.zeros_like(e), e)[0, 0])(w_)

            if ord_name == "mixed":
                return jax.jvp(lambda o_: grad_w(o_, t), (o,), (ao,))[1].reshape(1, -1)
            if ord_name == "forward over reverse":
                return jax.jvp(lambda w_: grad_w(o, w_), (t,), (am,))[1].reshape(1, -1)
            return jax.grad(lambda w_: jnp.vdot(grad_w(o, w_), am))(t).reshape(1, -1)

        def ref_grad(o, t, ao, am, c, ord_name=order):
            # The plain merge as written, each output by its total's share (FlashAttention's split-KV
            # combine), and JAX's own derivatives of it.
            def grad_w(o_, w_):
                return jax.grad(lambda e: c * jnp.sum(e / jnp.sum(e) * o_))(w_)

            if ord_name == "mixed":
                return jax.jvp(lambda o_: grad_w(o_, t), (o,), (ao,))[1].reshape(1, -1)
            if ord_name == "forward over reverse":
                return jax.jvp(lambda w_: grad_w(o, w_), (t,), (am,))[1].reshape(1, -1)
            return jax.grad(lambda w_: jnp.vdot(grad_w(o, w_), am))(t).reshape(1, -1)

        _on_par_jitted_and_op_by_op(
            ours_grad, ref_grad, draw, f"merge grad {order}", seeds=SECOND_ORDER_SEEDS)


def test_hoisted_row_stats_and_per_row_fold_retention():
    """Hoisted backward row reciprocals leave zero float divs in Mosaic kernels, preserve subnormals,
    and match unhoisted algebra; row 14087 per-row natural rewalk preserves below-reach folded bits."""
    from generation_support import _ON_CPU
    from reference_error import equations

    from dew.nn import division
    from dew.nn.float_bits import stored_zero
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import (
        attention_backward_algebra as bwd_algebra,
        attention_mosaic,
        attention_mosaic_backward as mosaic_bwd,
    )

    if _ON_CPU:
        q = jax.ShapeDtypeStruct((1, 4096, 16, 256), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((1, 4096, 4, 256), jnp.bfloat16)
        row = jax.ShapeDtypeStruct((1, 16, 4096), jnp.float32)
        kept = (row, row, jax.ShapeDtypeStruct((1, 16, 4096), jnp.int32),
                template.Split(jax.ShapeDtypeStruct((1, 16, 4096, 256), jnp.float32), row, row, row))
        with generation.assumed("sm90"):
            jaxpr = jax.make_jaxpr(lambda q_, k_, v_, do_, r_: attention_mosaic.backward(
                q_, k_, v_, template.spans(4096, 4096, 1, causal=True), None, do_, residuals=r_,
                accurate=False))(q, k, k, q, kept).jaxpr
        kernels = [e for e in equations(jaxpr) if e.primitive.name in ("pallas_call", "core_map", "mpmd_map")]
        assert kernels and not [inner for krn in kernels for inner in equations(krn.params)
                                if inner.primitive.name == "div"
                                and jnp.issubdtype(inner.outvars[0].aval.dtype, jnp.floating)]

    totals = jnp.array([0.0, 1.0, 3.5, 2.0 ** 126, 2.0 ** 127, 3.0 * (2.0 ** 126),
                        np.float32(2.0 ** -149)], jnp.float32)
    expected_inv = np.array(
        [1.0, 1.0, np.float32(1.0 / 3.5), np.float32(2.0 ** -126), np.float32(2.0 ** -127),
         np.float32(1.0 / (3.0 * 2.0 ** 126)), np.float32(np.inf)], np.float32)
    for got in (jax.jit(lambda p, t: mosaic_bwd._prepared_rows(p, t, accurate=True)[1])(
                    jnp.zeros_like(totals), totals),
                jax.jit(lambda t: division.software_divide(
                    jnp.float32(1.0), jnp.where(stored_zero(t), jnp.float32(1.0), t)))(totals)):
        np.testing.assert_array_equal(
            np.asarray(got, np.float32).view(np.uint32), expected_inv.view(np.uint32))

    logits = jnp.array([[-1.5, 0.25, -jnp.inf, 0.0], [2.0, -3.0, 1.0, 0.5],
                        [-jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf], [0.0, 0.0, 0.0, 0.0]], jnp.float32)
    products = jnp.array([[0.5, -1.0, 2.0, 0.25], [-0.25, 3.0, 0.5, -0.5],
                          [jnp.inf, -jnp.inf, 0.0, 1.0], [1.0, -1.0, 0.5, -0.5]], jnp.float32)
    peak, total = jnp.array([0.25, 2.0, -jnp.inf, 0.0]), jnp.array([3.5, 1.0, 0.0, 2.0 ** 126])
    anchor, delta = jnp.array([0.5, 0.25, 0.0, -0.25]), jnp.array([0.125, -0.5, 0.0, 0.75])
    seen = jnp.array([[True, True, False, True], [True, True, True, True],
                      [False, False, False, False], [True, True, True, True]])
    keep = jnp.array([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0],
                      [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], jnp.float32)
    at_anchor = jnp.array([[True, False, False, False], [False, False, True, False],
                           [False, False, False, False], [False, True, False, False]])
    for accurate in (False, True):
        r_pk, r_inv = mosaic_bwd._prepared_rows(peak, total, accurate=accurate)
        for a, b in zip(bwd_algebra.derived_weights(keys_first=False, accurate=accurate, inverted=False)
                        .mapped({"logits": logits, "peak": peak, "total": total}),
                        bwd_algebra.derived_weights(keys_first=False, accurate=accurate, inverted=True)
                        .mapped({"logits": logits, "peak": r_pk, "total": r_inv}), strict=True):
            np.testing.assert_array_equal(np.asarray(b), np.asarray(a))
        for dropped in (False, True):
            tiles = {"logits": logits, "products": products, "peak": peak, "total": total, "anchor": anchor,
                     "delta": delta, "seen": seen, "at_anchor": at_anchor,
                     **({"keep": keep} if dropped else {})}
            for a, b in zip(bwd_algebra.derived_cotangents(
                                keys_first=False, dropped=dropped, masked=True, accurate=accurate,
                                anchored=True, inverted=False).mapped(tiles),
                            bwd_algebra.derived_cotangents(
                                keys_first=False, dropped=dropped, masked=True, accurate=accurate,
                                anchored=True, inverted=True).mapped({**tiles, "peak": r_pk, "total": r_inv}),
                            strict=True):
                np.testing.assert_array_equal(np.asarray(b), np.asarray(a))


def test_walked_launches_keeps_below_reach_rows_folded_per_row():
    """Row 14087: per-row natural rewalk preserves below-reach folded bits in Mosaic and Triton forwards."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import attention_mosaic
    queries, keys, width = 16, 16, 32
    scale = float(width ** -0.5)
    streams = jax.random.split(jax.random.key(14087), 3)
    q_below = (200.0 * jax.random.normal(streams[0], (1, queries, 1, width), jnp.bfloat16)
               ).at[:, :, :, 0].set(jnp.bfloat16(2000.0))
    q_mixed = q_below.at[:, 0, :, 0].set(jnp.bfloat16(500000.0))
    q_high = jnp.broadcast_to(q_mixed[:, :1], q_mixed.shape)
    k_b = (0.01 * jax.random.normal(streams[1], (1, keys, 1, width), jnp.bfloat16)
           ).at[:, :, :, 0].set(jnp.bfloat16(1.0))
    v_b = 0.5 + 0.25 * jax.random.uniform(streams[2], (1, keys, 1, width), jnp.bfloat16, -1.0, 1.0)
    k_sp = jnp.concatenate([k_b] * 8, axis=1).at[:, 64:, :, 0].set(jnp.bfloat16(0.01))
    v_sp = jnp.concatenate([v_b] * 8, axis=1)
    sp16, sp128 = template.spans(queries, keys, 1), template.spans(queries, 128, 1)

    def check_rows(alone, nat, mixed, high, *, split_output: bool = False):
        if split_output:
            assert not np.array_equal(np.asarray(alone.padded[:, :, 1:queries]),
                                      np.asarray(nat.padded[:, :, 1:queries]))
            np.testing.assert_array_equal(np.asarray(mixed.padded[:, :, 1:queries]),
                                          np.asarray(alone.padded[:, :, 1:queries]))
            np.testing.assert_array_equal(np.asarray(mixed.stacked[:, :, :, :, 1:queries]),
                                          np.asarray(alone.stacked[:, :, :, :, 1:queries]))
            np.testing.assert_array_equal(np.asarray(mixed.padded[:, :, 0]), np.asarray(high.padded[:, :, 0]))
            np.testing.assert_array_equal(np.asarray(mixed.stacked[:, :, :, :, 0]),
                                          np.asarray(high.stacked[:, :, :, :, 0]))
            return
        a_l, n_l, m_l, h_l = map(jax.tree.leaves, (alone, nat, mixed, high))
        assert not np.array_equal(np.asarray(a_l[0][:, 1:]), np.asarray(n_l[0][:, 1:]))
        for pos, (a, m, h) in enumerate(zip(a_l, m_l, h_l, strict=True)):
            ax = 1 if pos == 0 else 2
            np.testing.assert_array_equal(np.take(np.asarray(m), range(1, queries), axis=ax),
                                          np.take(np.asarray(a), range(1, queries), axis=ax))
            np.testing.assert_array_equal(np.take(np.asarray(m), [0], axis=ax),
                                          np.take(np.asarray(h), [0], axis=ax))

    m_tiles = attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync")
    with generation.assumed("sm80"), tuning.pinned({attention_mosaic.MosaicForward: m_tiles}):
        for kept_mode, ka, va, cs, splits in (
                (template.Kept.NONE, k_b, v_b, sp16, 1),
                (template.Kept.SPLIT, k_b, v_b, sp16, 1),
                (template.Kept.OUTPUT, k_b, v_b * jnp.bfloat16(2.0 ** 123), sp16, 1),
                (template.Kept.OUTPUT, k_sp, v_sp, sp128, 2)):
            run_f = jax.jit(lambda q, r=kept_mode, k_=ka, v_=va, sp=cs, s=splits: attention_mosaic.forward(
                q, k_, v_, sp, scale=scale, natural=False, residuals=r, out_dtype=jnp.float32,
                splits=s, interpret=True))
            run_n = jax.jit(lambda q, r=kept_mode, k_=ka, v_=va, sp=cs, s=splits: attention_mosaic.forward(
                q, k_, v_, sp, scale=scale, natural=True, residuals=r, out_dtype=jnp.float32,
                splits=s, interpret=True))
            check_rows(run_f(q_below), run_n(q_below), run_f(q_mixed), run_f(q_high), split_output=splits > 1)

    with tuning.pinned({attention_triton.TritonForward: attention_triton.Tiles(16, 16, 4, 2)}):
        run_tf = jax.jit(lambda q: attention_triton.forward(
            q, k_b, v_b, sp16, scale=scale, natural=False, residuals=template.Kept.OUTPUT,
            out_dtype=jnp.float32, interpret=True))
        run_tn = jax.jit(lambda q: attention_triton.forward(
            q, k_b, v_b, sp16, scale=scale, natural=True, residuals=template.Kept.OUTPUT,
            out_dtype=jnp.float32, interpret=True))
        check_rows(run_tf(q_below), run_tn(q_below), run_tf(q_mixed), run_tf(q_high))


def test_a_fast_dq_finish_refines_d_by_its_plain_sum_and_an_accurate_one_keeps_what_it_lost():
    """Row 17615: `attention_gradient.dq_finish` (the Mosaic backward's and the shared dQ walk's) refines D
    in a fast call by its plain sum, as the reference's, stating no low part (`lost` zero) where the sum
    rounds; an accurate call's keeps what its rounding lost, so its D and low part restore the exact sum."""
    from dew.nn.kernels.templates import attention_gradient as gradient

    rows, columns = jnp.ones((1, 2), jnp.float32), jnp.ones((1, 2, 4), jnp.float32)
    tiny = 2.0 ** -30  # refined D beside a unit D: their fp32 sum rounds it away
    sums = gradient.DqSums(dq=columns, residual=rows * tiny, mass=rows, grads=(), weighed=(),
                           keyed=columns * 0.0, keyed_mass=rows * 0.0, keyed_shift=rows * gradient.NO_SHIFT)
    zeros = rows * 0.0
    finished = {accurate: gradient.dq_finish(sums, rows, zeros, rows * -jnp.inf, (zeros, zeros), zeros, zeros,
                                             rows, accurate=accurate)
                for accurate in (False, True)}
    (_, fast_delta, fast_lost, *_), (_, delta, lost, *_) = finished[False], finished[True]
    np.testing.assert_array_equal(fast_delta, rows)
    np.testing.assert_array_equal(fast_lost, zeros)
    np.testing.assert_array_equal(delta, rows)
    np.testing.assert_array_equal(lost, rows * tiny)
