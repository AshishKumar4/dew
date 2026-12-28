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
    forced `xla` (forward values and exact bias gradients) and native Rime lowering (row 20830)."""
    from dew.nn.kernels.lowered import reached_operations, rime_launch

    rng = np.random.default_rng(20830)
    x = jnp.asarray(rng.integers(-2, 3, size=(2, 64, 128)), jnp.bfloat16)
    w_shared = jnp.asarray(rng.integers(-2, 3, size=(128, 256)), jnp.bfloat16)
    w_mapped = jnp.asarray(rng.integers(-2, 3, size=(2, 128, 256)), jnp.bfloat16)
    b_shared = jnp.asarray(rng.normal(0.0, 0.5, size=(256,)), jnp.float32)
    b_mapped = jnp.asarray(rng.normal(0.0, 0.5, size=(2, 256)), jnp.float32)
    cot = jnp.asarray(rng.normal(0.0, 0.25, size=(2, 64, 256)), jnp.float32)

    def ref_shared_w(x_, w_, b_, mapped_bias: bool):
        acc = jnp.einsum("bmk,kn->bmn", x_.astype(jnp.float32), w_.astype(jnp.float32))
        b_view = b_[:, None, :] if mapped_bias else b_[None, None, :]
        return (acc + b_view).astype(jnp.bfloat16)

    def ref_mapped_w(x_, w_, b_, mapped_bias: bool):
        acc = jnp.einsum("bmk,bkn->bmn", x_.astype(jnp.float32), w_.astype(jnp.float32))
        b_view = b_[:, None, :] if mapped_bias else b_[None, None, :]
        return (acc + b_view).astype(jnp.bfloat16)

    def run_shared_w(x_, w_, b_, mapped_bias: bool, *, interpret: bool):
        def one(xi, bi):
            ep = ColumnLocal(lambda acc: (acc + jnp.broadcast_to(bi, acc.shape)).astype(jnp.bfloat16), rows_local=True)
            return gemm.gemm(xi, w_, epilogue=Hook(ep), out_dtype=jnp.bfloat16, interpret_on_cpu=interpret)

        return jax.vmap(one, in_axes=(0, 0 if mapped_bias else None))(x_, b_)

    def run_mapped_w(x_, w_, b_, mapped_bias: bool, *, interpret: bool):
        def one(xi, wi, bi):
            ep = ColumnLocal(lambda acc: (acc + jnp.broadcast_to(bi, acc.shape)).astype(jnp.bfloat16), rows_local=True)
            return gemm.gemm(xi, wi, epilogue=Hook(ep), out_dtype=jnp.bfloat16, interpret_on_cpu=interpret)

        return jax.vmap(one, in_axes=(0, 0, 0 if mapped_bias else None))(x_, w_, b_)

    # 1. Forced XLA route: forward values and bias gradients for shared and mapped biases (both shared & mapped w).
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
        for mapped_bias, bias in ((False, b_shared), (True, b_mapped)):
            for fn, ref, w in (
                (run_shared_w, ref_shared_w, w_shared),
                (run_mapped_w, ref_mapped_w, w_mapped),
            ):
                got_y = jax.jit(lambda x_, b_: fn(x_, w, b_, mapped_bias, interpret=True))(x, bias)
                want_y = ref(x, w, bias, mapped_bias)
                np.testing.assert_allclose(np.asarray(got_y, np.float32), np.asarray(want_y, np.float32), atol=1e-2)
                got_db = jax.jit(
                    jax.grad(lambda b_: jnp.sum(fn(x, w, b_, mapped_bias, interpret=True).astype(jnp.float32) * cot))
                )(bias)
                want_db = jax.grad(lambda b_: jnp.sum(ref(x, w, b_, mapped_bias).astype(jnp.float32) * cot))(bias)
                np.testing.assert_allclose(np.asarray(got_db), np.asarray(want_db), rtol=2e-2, atol=2e-2)

    # 2. Native Rime route on compile-only sm103: shared & mapped biases lower cleanly to fused `rime.gemm` /
    #    `rime.grouped_gmm` (forward and bias-gradient VJP).
    gpu = generation.compile_only_gpus("sm103")[0]
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="rime"), jax.default_device(gpu):
        xs = jax.ShapeDtypeStruct(x.shape, x.dtype)
        ws = jax.ShapeDtypeStruct(w_shared.shape, w_shared.dtype)
        wm = jax.ShapeDtypeStruct(w_mapped.shape, w_mapped.dtype)
        cs = jax.ShapeDtypeStruct(cot.shape, cot.dtype)
        for mapped_bias, b_arr in ((False, b_shared), (True, b_mapped)):
            bs = jax.ShapeDtypeStruct(b_arr.shape, b_arr.dtype)
            for fn, w_sds, want_op in (
                (run_shared_w, ws, "rime.gemm"),
                (run_mapped_w, wm, "rime.grouped_gmm"),
            ):
                low_fwd = jax.jit(lambda x_, w_, b_: fn(x_, w_, b_, mapped_bias, interpret=False)).lower(xs, w_sds, bs)
                found = reached_operations(
                    low_fwd,
                    lambda op: (str(op.attributes["composite_attributes"])
                                if rime_launch(op) == want_op else None),
                )
                assert found and any("hook" in attrs for attrs in found), (mapped_bias, want_op, found)
                low_bwd = jax.jit(
                    jax.grad(lambda b_, x_, w_, c_: jnp.sum(
                        fn(x_, w_, b_, mapped_bias, interpret=False).astype(jnp.float32) * c_
                    ))
                ).lower(bs, xs, w_sds, cs)
                assert low_bwd.as_text()
