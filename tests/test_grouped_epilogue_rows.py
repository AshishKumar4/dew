"""The visible grouped epilogue's domain is every logical output row, including the unrouted tail."""


import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.hooks import Hook
from tests.reference_error import assert_rows_near


def test_a_scaled_grouped_products_whole_output_epilogue_runs_on_its_sums():
    """A grouped blockwise FP8 product named to Rime, its epilogue one no element program says
    (`a + a[:1]`): the epilogue takes its whole sums (row 15323: the template's scaled launch hands no
    epilogue off, and ran the bare product, 512 an entry), the launch's fp32 sums through it in XLA a route
    of its own, which reports why (row 20262: it was logged alone)."""
    rows, depth, width, groups = 256, 512, 256, 4
    codes = jnp.ones((rows, depth), jnp.float8_e4m3fn)
    bank = jnp.ones((groups, width, depth), jnp.float8_e4m3fn)
    row_scales = jnp.ones((depth // 128, rows), jnp.float32)
    column_scales = jnp.ones((groups, depth // 128, width // 128), jnp.float32)

    def run(x, w):
        return gemm.blockwise_fp8_finished(x, w, jnp.full((groups,), rows // groups, jnp.int32), row_scales,
                                           column_scales, epilogue=Hook(lambda a: a + a[:1]),
                                           out_dtypes=(jnp.float32,))

    with generation.assumed('sm90'), generation.chosen(blockwise_fp8='rime'), generation.routes() as routes:
        (got,) = jax.jit(run)(codes, bank)
    np.testing.assert_array_equal(np.asarray(got), np.full((rows, width), 2.0 * depth, np.float32))
    (route,) = (route for route in routes if route.choice == generation.Choice.BLOCKWISE_FP8)
    assert (route.kernel, route.refusal.code, route.refusal.kind) == ('rime_sums', 'program', 'handoff'), (
        route)


_GLOBAL_STATE: dict[str, jax.Array] = {}


def _global_closed_epilogue(acc):
    return acc + _GLOBAL_STATE["bias"]


def test_hook_uint8_side_arithmetic_wraps_and_closed_device_bias_lifts_without_d2h():
    """Uint8 side arithmetic narrows after every operation so 255 + uint8(1) wraps to 0 (matching JAX/XLA),
    and concrete closed-over device arrays lift to typed Rime side operands without D2H copies."""
    from dew._rime import hooks as rime_hooks
    from dew.nn.kernels.hooks import Side

    rows, depth, width = 64, 64, 64
    rng = np.random.default_rng(20644)
    lhs = jnp.asarray(rng.normal(size=(rows, depth)), jnp.bfloat16)
    rhs = jnp.asarray(rng.normal(size=(depth, width)), jnp.bfloat16)

    # 1. Uint8 side wrap-around: add, sub, mul, bitwise not, and shift left all narrow to 8 bits.
    sentinels = jnp.asarray(np.resize(np.array([255, 0, 1, 128, 16], np.uint8), (width,)), jnp.uint8)

    def u8_epilogue(acc, mask):
        wrapped_add = (mask + jnp.uint8(1)) == jnp.uint8(0)
        wrapped_sub = (mask - jnp.uint8(1)) == jnp.uint8(255)
        wrapped_mul = (mask * jnp.uint8(16)) == jnp.uint8(0)
        wrapped_not = (~mask) == jnp.uint8(255)
        wrapped_shl = (mask << jnp.uint8(1)) == jnp.uint8(0)
        keep = wrapped_add | wrapped_sub | wrapped_mul | wrapped_not | wrapped_shl
        return jnp.where(keep, acc, jnp.float32(0.0))

    prog = rime_hooks.program(
        u8_epilogue, 1, [(jax.ShapeDtypeStruct((width,), jnp.uint8), ("columns",))],
        ("rows", "columns"), jnp.float32, (jnp.float32,), tile=(rows, width))
    acc_probe = jnp.asarray(rng.normal(size=(rows, width)), jnp.float32)
    (eval_u8,) = rime_hooks.apply(
        prog.text, [acc_probe], [sentinels],
        rows=jnp.arange(rows, dtype=jnp.int32)[:, None],
        cols=jnp.arange(width, dtype=jnp.int32)[None, :])
    np.testing.assert_array_equal(np.asarray(eval_u8), np.asarray(u8_epilogue(acc_probe, sentinels)))

    with generation.assumed("sm100"), generation.chosen(grouped_matmul="rime"), generation.routes() as routes:
        got_u8 = jax.jit(lambda a, b, m: gemm.gemm(
            a, b, epilogue=Hook(u8_epilogue, (Side(m, ("columns",)),)), out_dtype=jnp.float32,
            precision=jax.lax.Precision.DEFAULT))(lhs, rhs, sentinels)
    assert any(r.choice == generation.Choice.GROUPED_MATMUL and r.kernel == "rime" for r in routes), routes
    ref_u8 = u8_epilogue(jax.lax.dot_general(
        lhs, rhs, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32), sentinels)
    np.testing.assert_array_equal(np.asarray(got_u8), np.asarray(ref_u8))

    # 1b. Float -> narrow unsigned conversion saturates like XLA fptoui.sat (300.7 -> 255, -3.0 -> 0,
    # NaN -> 0) rather than wrapping modulo 256.
    def f32_to_u8_epilogue(acc):
        return acc.astype(jnp.uint8).astype(jnp.float32)

    sat_prog = rime_hooks.program(f32_to_u8_epilogue, 1, (), ("rows", "columns"), jnp.float32,
                                  (jnp.float32,), tile=(rows, width))
    sat_probe = jnp.full((rows, width), 123.9, jnp.float32)
    sat_probe = sat_probe.at[:, 0].set(300.7).at[:, 1].set(-3.0).at[:, 2].set(jnp.nan).at[:, 3].set(255.0)
    (eval_sat,) = rime_hooks.apply(
        sat_prog.text, [sat_probe], [],
        rows=jnp.arange(rows, dtype=jnp.int32)[:, None],
        cols=jnp.arange(width, dtype=jnp.int32)[None, :])
    np.testing.assert_array_equal(np.asarray(eval_sat), np.asarray(f32_to_u8_epilogue(sat_probe)))
    sat_lhs = jnp.full((rows, depth), 2.5, jnp.bfloat16).at[0].set(-1.0)
    sat_rhs = jnp.full((depth, width), 2.0, jnp.bfloat16)
    with generation.assumed("sm100"), generation.chosen(grouped_matmul="rime"), generation.routes() as routes:
        got_sat = jax.jit(lambda a, b: gemm.gemm(
            a, b, epilogue=Hook(f32_to_u8_epilogue), out_dtype=jnp.float32,
            precision=jax.lax.Precision.DEFAULT))(sat_lhs, sat_rhs)
    assert any(r.choice == generation.Choice.GROUPED_MATMUL and r.kernel == "rime" for r in routes), routes
    ref_sat = f32_to_u8_epilogue(jax.lax.dot_general(
        sat_lhs, sat_rhs, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32))
    np.testing.assert_array_equal(np.asarray(got_sat), np.asarray(ref_sat))

    # 2. Closed-over concrete device arrays (vector bias + scalar gain) lift to typed side operands
    # without copying to host under transfer_guard("disallow"), and differentiate cleanly w.r.t. (lhs, rhs).
    closed_bias = jnp.asarray(rng.normal(size=(width,)), jnp.float32)
    closed_gain = jnp.asarray(0.75, jnp.float32)

    def closed_epilogue(acc):
        return acc * closed_gain + closed_bias

    def run_closed(a, b):
        return gemm.gemm(a, b, epilogue=Hook(closed_epilogue), out_dtype=jnp.bfloat16,
                         precision=jax.lax.Precision.DEFAULT)

    def ref_closed(a, b):
        acc = jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        return (acc * closed_gain + closed_bias).astype(jnp.bfloat16)

    with (jax.transfer_guard_device_to_host("disallow"), generation.assumed("sm100"),
          generation.chosen(grouped_matmul="rime"), generation.routes() as routes):
        assert gemm.epilogue_capable(
            lhs, rhs, out_dtype=jnp.bfloat16, precision=jax.lax.Precision.DEFAULT,
            epilogue=Hook(closed_epilogue))
        eager_closed = run_closed(lhs, rhs)
        jax.jit(run_closed).trace(lhs, rhs)
    assert any(r.choice == generation.Choice.GROUPED_MATMUL and r.kernel == "rime" for r in routes), routes
    with generation.assumed("sm100"), generation.chosen(grouped_matmul="rime"):
        got_closed = jax.jit(run_closed)(lhs, rhs)
        grads_got = jax.jit(jax.grad(lambda a, b: run_closed(a, b).astype(jnp.float32).sum(), (0, 1)))(
            lhs, rhs)
    grads_ref = jax.jit(jax.grad(lambda a, b: ref_closed(a, b).astype(jnp.float32).sum(), (0, 1)))(lhs, rhs)
    expected_closed = np.asarray(ref_closed(lhs, rhs), np.float32)
    np.testing.assert_array_equal(np.asarray(eager_closed, np.float32), expected_closed)
    np.testing.assert_array_equal(np.asarray(got_closed, np.float32), expected_closed)
    for g_got, g_ref in zip(grads_got, grads_ref, strict=True):
        np.testing.assert_array_equal(np.asarray(g_got, np.float32), np.asarray(g_ref, np.float32))

    # 3. Traced + concrete closure with custom_jvp (`silu`) lifts through the same path and differentiates
    # cleanly w.r.t. `(lhs, rhs, traced_gain)`.
    traced_gain = jnp.asarray(rng.normal(size=(width,)), jnp.float32)

    def run_traced(a, b, g):
        return gemm.gemm(
            a, b, epilogue=Hook(lambda acc: jax.nn.silu(acc) * g + closed_bias),
            out_dtype=jnp.bfloat16, precision=jax.lax.Precision.DEFAULT)

    def ref_traced(a, b, g):
        acc = jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        return (jax.nn.silu(acc) * g + closed_bias).astype(jnp.bfloat16)

    with (jax.transfer_guard_device_to_host("disallow"), generation.assumed("sm100"),
          generation.chosen(grouped_matmul="rime")):
        jax.jit(run_traced).trace(lhs, rhs, traced_gain)
    with generation.assumed("sm100"), generation.chosen(grouped_matmul="rime"):
        t_got = jax.jit(jax.grad(lambda a, b, g: run_traced(a, b, g).astype(jnp.float32).sum(),
                                 (0, 1, 2)))(lhs, rhs, traced_gain)
    t_ref = jax.jit(jax.grad(lambda a, b, g: ref_traced(a, b, g).astype(jnp.float32).sum(),
                             (0, 1, 2)))(lhs, rhs, traced_gain)
    assert_rows_near(t_got[0], t_ref[0], "traced silu d_lhs", scaled=1e-2)
    assert_rows_near(t_got[1], t_ref[1], "traced silu d_rhs", scaled=1e-2)
    assert_rows_near(t_got[2][None], t_ref[2][None], "traced silu d_gain", scaled=1e-5)

    # 4. Module-level global concrete array lifts via the trace alone (no heuristic closure walker).
    _GLOBAL_STATE["bias"] = closed_bias
    try:
        with (jax.transfer_guard_device_to_host("disallow"), generation.assumed("sm100"),
              generation.chosen(grouped_matmul="rime"), generation.routes() as routes):
            got_global = gemm.gemm(lhs, rhs, epilogue=Hook(_global_closed_epilogue),
                                   out_dtype=jnp.bfloat16, precision=jax.lax.Precision.DEFAULT)
        assert any(
            r.choice == generation.Choice.GROUPED_MATMUL and r.kernel == "rime" for r in routes), routes
        ref_global = (jax.lax.dot_general(
            lhs, rhs, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32) + closed_bias).astype(
                jnp.bfloat16)
        np.testing.assert_array_equal(np.asarray(got_global, np.float32), np.asarray(ref_global, np.float32))
    finally:
        _GLOBAL_STATE.clear()



