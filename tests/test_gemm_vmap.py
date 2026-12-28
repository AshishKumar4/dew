"""`gemm.gemm` under `jax.vmap`: batch dimensions folded into one launch's groups, singleton-group
sides and named kernel kept, an unfolded call's named kernel lowered."""


import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import gemm, generation
from dew.nn.kernels._gemm.hooks import ColumnLocal
from dew.nn.kernels.hooks import Hook


@jax.custom_vjp
def _reverse_only(acc):
    """An identity epilogue that defines reverse mode alone: its pullback `acc * dy`, no forward mode."""
    return acc


_reverse_only.defvjp(lambda acc: (acc, acc), lambda acc, dy: (acc * dy,))


def test_a_vmapped_products_reverse_only_epilogue_takes_its_own_pullback():
    """A `Hook` epilogue, `_reverse_only` a custom_vjp identity: the batch traced its forward derivative for
    its output's type and refused the hook (row 15230)."""
    rng = np.random.default_rng(15230)
    x = jnp.asarray(rng.integers(-2, 3, size=(3, 128, 64)), jnp.float32)
    w = jnp.asarray(rng.integers(-2, 3, size=(64, 128)), jnp.float32)

    def one(rows):
        return gemm.gemm(rows, w, epilogue=Hook(_reverse_only), out_dtype=jnp.float32, interpret_on_cpu=True)

    mapped = jax.vmap(one)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        got = jax.grad(lambda x: jnp.sum(mapped(x)))(x)
    weights = np.asarray(w, np.float64)
    want = np.asarray(x, np.float64) @ weights @ weights.T
    np.testing.assert_array_equal(np.asarray(got, np.float64), want)


def test_vmapped_gemm_lifted_column_local_bias_forward_and_grad_xla_and_native():
    """`jax.vmap` over `gemm.gemm` on BF16 `[2, 64, 128]` with `ColumnLocal(rows_local=True)` capturing a
    shared `[256]` or mapped `[2, 256]` bias preserves the logical `(64, 256)` hook domain across both
    forced `xla` (forward values and `(b, x, w)` pullbacks) and native Rime lowering (row 20830)."""
    from reference_error import assert_rows_near

    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.telemetry import hlo

    rng = np.random.default_rng(20830)
    x = jnp.asarray(rng.integers(-2, 3, size=(2, 64, 128)), jnp.bfloat16)
    w_shared = jnp.asarray(rng.integers(-2, 3, size=(128, 256)), jnp.bfloat16)
    w_mapped = jnp.asarray(rng.integers(-2, 3, size=(2, 128, 256)), jnp.bfloat16)
    b_shared = jnp.asarray(rng.normal(0.0, 0.5, size=(256,)), jnp.float32)
    b_mapped = jnp.asarray(rng.normal(0.0, 0.5, size=(2, 256)), jnp.float32)
    cot = jnp.asarray(rng.normal(0.0, 0.25, size=(2, 64, 256)), jnp.float32)

    def ref_eval(x_, w_, b_, *, mapped_w: bool, mapped_bias: bool):
        spec = "bmk,bkn->bmn" if mapped_w else "bmk,kn->bmn"
        acc = jnp.einsum(spec, x_.astype(jnp.float32), w_.astype(jnp.float32))
        b_view = b_[:, None, :] if mapped_bias else b_[None, None, :]
        return jax.nn.silu(acc + b_view).astype(jnp.bfloat16)

    def vmap_run(x_, w_, b_, *, mapped_w: bool, mapped_bias: bool, interpret: bool):
        def one(xi, wi, bi):
            ep = ColumnLocal(
                lambda acc: jax.nn.silu(
                    acc + jnp.broadcast_to(bi, acc.shape)
                ).astype(jnp.bfloat16),
                rows_local=True,
            )
            return gemm.gemm(
                xi, wi, epilogue=Hook(ep), out_dtype=jnp.bfloat16,
                precision=jax.lax.Precision.DEFAULT, interpret_on_cpu=interpret,
            )

        in_axes = (0, 0 if mapped_w else None, 0 if mapped_bias else None)
        return jax.vmap(one, in_axes=in_axes)(x_, w_, b_)

    def check_xla_case(w_arr, b_arr, *, mapped_w: bool, mapped_bias: bool):
        def fwd(x_, w_, b_):
            return vmap_run(x_, w_, b_, mapped_w=mapped_w, mapped_bias=mapped_bias, interpret=True)

        def loss_got(b_, x_, w_):
            return jnp.sum(fwd(x_, w_, b_).astype(jnp.float32) * cot)

        def loss_ref(b_, x_, w_):
            out = ref_eval(x_, w_, b_, mapped_w=mapped_w, mapped_bias=mapped_bias)
            return jnp.sum(out.astype(jnp.float32) * cot)

        got_y = jax.jit(fwd)(x, w_arr, b_arr)
        want_y = ref_eval(x, w_arr, b_arr, mapped_w=mapped_w, mapped_bias=mapped_bias)
        assert_rows_near(got_y, want_y, f"vmap_fwd_{mapped_w}_{mapped_bias}", scaled=2e-2)
        got_grads = jax.jit(jax.grad(loss_got, argnums=(0, 1, 2)))(b_arr, x, w_arr)
        want_grads = jax.grad(loss_ref, argnums=(0, 1, 2))(b_arr, x, w_arr)
        for idx, (got_g, want_g) in enumerate(zip(got_grads, want_grads, strict=True)):
            got_2d = got_g[:, None] if got_g.ndim == 1 else got_g
            want_2d = want_g[:, None] if want_g.ndim == 1 else want_g
            assert_rows_near(
                got_2d, want_2d, f"vmap_grad_{mapped_w}_{mapped_bias}_{idx}", scaled=5e-2
            )

    def check_native_case(xs, w_sds, bs, cs, *, mapped_w: bool, mapped_bias: bool, want_op: str):
        def fwd(x_, w_, b_):
            return vmap_run(x_, w_, b_, mapped_w=mapped_w, mapped_bias=mapped_bias, interpret=False)

        def hook_attrs(op):
            return str(op.attributes["composite_attributes"]) if rime_launch(op) == want_op else None

        low_fwd = jax.jit(fwd).lower(xs, w_sds, bs)
        found = reached_operations(low_fwd, hook_attrs)
        assert found and any("hook" in attrs for attrs in found), (mapped_w, mapped_bias, found)
        (fwd_mod,) = hlo.compiled_modules(low_fwd.compile())
        fwd_rime = sum(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(fwd_mod))
        assert fwd_rime >= 1, (mapped_w, mapped_bias, fwd_rime)

        def loss_native(b_, x_, w_, c_):
            return jnp.sum(fwd(x_, w_, b_).astype(jnp.float32) * c_)

        bwd_fn = jax.value_and_grad(loss_native, argnums=(0, 1, 2))
        val_sds, grad_sds = jax.eval_shape(bwd_fn, bs, xs, w_sds, cs)
        assert val_sds.shape == (), val_sds
        bwd_shapes = tuple(a.shape for a in grad_sds)
        assert bwd_shapes == (bs.shape, xs.shape, w_sds.shape), bwd_shapes
        low_bwd = jax.jit(bwd_fn).lower(bs, xs, w_sds, cs)
        bwd_launches = reached_operations(low_bwd, rime_launch)
        bwd_hooks = reached_operations(low_bwd, hook_attrs)
        if mapped_w:
            assert {"rime.grouped_gmm", "rime.batched_gemm", "rime.grouped_tgmm"} <= set(bwd_launches), (
                mapped_w, mapped_bias, bwd_launches,
            )
        else:
            assert bwd_launches.count("rime.gemm") >= 2, (mapped_w, mapped_bias, bwd_launches)
            assert "rime.grouped_tgmm" in bwd_launches, (mapped_w, mapped_bias, bwd_launches)
        assert any("hook" in attrs for attrs in bwd_hooks), (mapped_w, mapped_bias, bwd_hooks)
        (bwd_mod,) = hlo.compiled_modules(low_bwd.compile())
        bwd_rime = sum(op.custom_call_target == "__rime$kernel" for op in hlo.instructions(bwd_mod))
        assert bwd_rime >= 3, (mapped_w, mapped_bias, bwd_rime)

    with generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
        for mapped_bias, bias in ((False, b_shared), (True, b_mapped)):
            for mapped_w, w in ((False, w_shared), (True, w_mapped)):
                check_xla_case(w, bias, mapped_w=mapped_w, mapped_bias=mapped_bias)

    gpu = generation.compile_only_gpus("sm103")[0]
    with (generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"),
          jax.default_device(gpu)):
        xs = jax.ShapeDtypeStruct(x.shape, x.dtype)
        ws = jax.ShapeDtypeStruct(w_shared.shape, w_shared.dtype)
        wm = jax.ShapeDtypeStruct(w_mapped.shape, w_mapped.dtype)
        cs = jax.ShapeDtypeStruct(cot.shape, cot.dtype)
        for mapped_bias, b_arr in ((False, b_shared), (True, b_mapped)):
            bs = jax.ShapeDtypeStruct(b_arr.shape, b_arr.dtype)
            for mapped_w, w_sds, want_op in (
                (False, ws, "rime.gemm"),
                (True, wm, "rime.grouped_gmm"),
            ):
                check_native_case(
                    xs, w_sds, bs, cs,
                    mapped_w=mapped_w, mapped_bias=mapped_bias, want_op=want_op,
                )
