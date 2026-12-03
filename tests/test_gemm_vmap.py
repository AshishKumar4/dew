"""A GEMM over vmapped operands (`gemm.gemm` under `jax.vmap`): its batch dimensions folded into one
launch's groups, its singleton-group sides and named kernel kept, and an unfolded call's named kernel
lowered."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import lowers
from reference_error import assert_as_exact

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


def test_vmap_folds_batch_dimensions_into_single_gemm_launch():
    """`jax.vmap` of `gemm.gemm` folds `[B, M, K] @ [K, N]` into one `[B*M, K] @ [K, N]` dense launch and
    `[B, M, K] @ [B, K, N]` into one grouped launch with `group_sizes=[M]*B`; forward, `vmap(grad)`,
    `grad(vmap)`, and nested `vmap(vmap)` hold check 1 on interpreted Mosaic GPU (row 6104)."""
    batch, rows, depth, width = 3, 64, 64, 64

    def draw_shared(seed):
        rng = np.random.default_rng(6104 + seed)
        xs = jnp.asarray(rng.standard_normal((batch, rows, depth)) / np.sqrt(depth), jnp.bfloat16)
        w = jnp.asarray(rng.standard_normal((depth, width)) / np.sqrt(depth), jnp.bfloat16)
        cot = jnp.asarray(rng.standard_normal((batch, rows, width)), jnp.bfloat16)
        return xs, w, cot

    def draw_batched_w(seed):
        rng = np.random.default_rng(61040 + seed)
        xs = jnp.asarray(rng.standard_normal((batch, rows, depth)) / np.sqrt(depth), jnp.bfloat16)
        ws = jnp.asarray(rng.standard_normal((batch, depth, width)) / np.sqrt(depth), jnp.bfloat16)
        cot = jnp.asarray(rng.standard_normal((batch, rows, width)), jnp.bfloat16)
        return xs, ws, cot

    # 1. Verify single folded launch of B*M rows (shared W) and B groups (batched W) under assumed sm90.
    xs0, w0, _ = draw_shared(0)
    xs1, ws1, _ = draw_batched_w(0)
    from kernel_outputs import launched_outputs

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        found_shared = launched_outputs(
            jax.vmap(lambda a: gemm.gemm(a, w0, out_dtype=jnp.bfloat16, interpret_on_cpu=True)), xs0)
        assert len(found_shared) == 1
        assert found_shared[0][1][0].shape == (batch * rows, width)

        found_grouped = launched_outputs(
            jax.vmap(lambda a, b: gemm.gemm(a, b, out_dtype=jnp.bfloat16, interpret_on_cpu=True)), xs1, ws1)
        assert len(found_grouped) == 1
        assert found_grouped[0][1][0].shape == (batch * rows, width)

        # Nested vmap(vmap) folds [2, 3, 64, 64] -> [384, 64] in one launch.
        xs2 = jnp.stack([xs0, xs0 * jnp.bfloat16(0.5)])
        found_nested = launched_outputs(
            jax.vmap(jax.vmap(lambda a: gemm.gemm(a, w0, out_dtype=jnp.bfloat16, interpret_on_cpu=True))),
            xs2)
        assert len(found_nested) == 1
        assert found_nested[0][1][0].shape == (2 * batch * rows, width)
    # 2. Check 1 on vmap-of-grad and grad-of-vmap for shared W and batched W.
    def vmap_of_grad_shared(xs, w, cot):
        def one_grad(a, b, c):
            return jax.grad(lambda x, y: jnp.sum(
                gemm.gemm(x, y, out_dtype=jnp.bfloat16, interpret_on_cpu=True).astype(jnp.float32)
                * c.astype(jnp.float32)), argnums=(0, 1))(a, b)
        with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
            return jax.vmap(one_grad, in_axes=(0, None, 0))(xs, w, cot)

    def vmap_of_grad_shared_ref(xs, w, cot, *, dtype=jnp.float32):
        def one_grad(a, b, c):
            return jax.grad(lambda x, y: jnp.sum(
                jax.lax.dot(x, y, preferred_element_type=dtype).astype(
                    jnp.bfloat16 if dtype == jnp.float32 else dtype).astype(dtype) * c.astype(dtype)),
                argnums=(0, 1))(a, b)
        if dtype == jnp.float64:
            return jax.vmap(one_grad, in_axes=(0, None, 0))(
                xs.astype(dtype), w.astype(dtype), cot.astype(dtype))
        return jax.vmap(one_grad, in_axes=(0, None, 0))(xs, w, cot)

    assert_as_exact(vmap_of_grad_shared, jax.jit(vmap_of_grad_shared_ref), draw_shared,
                    "vmap(grad(gemm)) shared W", seeds=8,
                    truth_fn=functools.partial(vmap_of_grad_shared_ref, dtype=jnp.float64))

    def grad_of_vmap_batched(xs, ws, cot):
        def loss(a, b):
            y = jax.vmap(lambda x, m: gemm.gemm(x, m, out_dtype=jnp.bfloat16,
                                                interpret_on_cpu=True))(a, b)
            return jnp.sum(y.astype(jnp.float32) * cot.astype(jnp.float32))
        with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
            return jax.grad(loss, argnums=(0, 1))(xs, ws)

    def grad_of_vmap_batched_ref(xs, ws, cot, *, dtype=jnp.float32):
        def loss(a, b):
            y = jax.vmap(lambda x, m: jax.lax.dot(x, m, preferred_element_type=dtype).astype(
                jnp.bfloat16 if dtype == jnp.float32 else dtype))(a, b)
            return jnp.sum(y.astype(dtype) * cot.astype(dtype))
        if dtype == jnp.float64:
            return jax.grad(loss, argnums=(0, 1))(xs.astype(dtype), ws.astype(dtype))
        return jax.grad(loss, argnums=(0, 1))(xs, ws)

    assert_as_exact(grad_of_vmap_batched, jax.jit(grad_of_vmap_batched_ref), draw_batched_w,
                    "grad(vmap(gemm)) batched W", seeds=8,
                    truth_fn=functools.partial(grad_of_vmap_batched_ref, dtype=jnp.float64))


def test_vmap_folds_singleton_group_sides_and_preserves_named_dispatch():
    """Vmapped dense `gemm` and `gemm_t` fold both unmapped `(1, N)` and mapped `(B, 1, N)` singleton
    `('groups', ...)` sides cleanly without crashing, and unfoldable vmapped calls preserve named dispatch
    (`cutlass`/`xla`), a forced Pallas kernel run once a batch element as its unmapped calls (row 6104)."""
    from dew.nn.kernels import selection

    rng = np.random.default_rng(61042)
    b, m, k, n = 3, 64, 64, 64
    xs = jnp.asarray(rng.standard_normal((b, m, k)) / np.sqrt(k), jnp.bfloat16)
    ws = jnp.asarray(rng.standard_normal((b, k, n)) / np.sqrt(k), jnp.bfloat16)
    shared_bias = jnp.asarray(rng.standard_normal((1, n)), jnp.float32)
    mapped_bias = jnp.asarray(rng.standard_normal((b, 1, n)), jnp.float32)
    shared_scale = jnp.asarray(rng.uniform(0.5, 1.5, (1, k)), jnp.bfloat16)
    mapped_scale = jnp.asarray(rng.uniform(0.5, 1.5, (b, 1, k)), jnp.bfloat16)
    dys = jnp.asarray(rng.standard_normal((b, m, n)) / np.sqrt(n), jnp.bfloat16)

    def add_bias(acc, bias):
        return acc + bias

    def mul_scale(rows, scale):
        return rows * scale

    # Unmapped (1, N) and mapped (B, 1, N) ('groups', 'columns') epilogue under batched rhs.
    y_shared = jax.vmap(
        lambda x, w: gemm.gemm(x, w, epilogue=Hook(add_bias, (Side(shared_bias, ("groups", "columns")),)),
                               out_dtype=jnp.bfloat16),
        in_axes=(0, 0))(xs, ws)
    y_mapped = jax.vmap(
        lambda x, w, bias: gemm.gemm(x, w, epilogue=Hook(add_bias, (Side(bias, ("groups", "columns")),)),
                                     out_dtype=jnp.bfloat16),
        in_axes=(0, 0, 0))(xs, ws, mapped_bias)
    ref_shared = jnp.stack([
        gemm.gemm(xs[i], ws[i], epilogue=Hook(add_bias, (Side(shared_bias, ("groups", "columns")),)),
                  out_dtype=jnp.bfloat16) for i in range(b)])
    ref_mapped = jnp.stack([
        gemm.gemm(xs[i], ws[i], epilogue=Hook(add_bias, (Side(mapped_bias[i], ("groups", "columns")),)),
                  out_dtype=jnp.bfloat16) for i in range(b)])
    np.testing.assert_array_equal(np.asarray(y_shared), np.asarray(ref_shared))
    np.testing.assert_array_equal(np.asarray(y_mapped), np.asarray(ref_mapped))

    # Unmapped (1, K) and mapped (B, 1, K) ('groups', 'depth') prologue in vmapped dense gemm_t.
    dw_shared = jax.vmap(
        lambda x, dy: gemm.gemm_t(x, dy, None,
                                  prologue=Hook(mul_scale, (Side(shared_scale, ("groups", "depth")),)),
                                  out_dtype=jnp.float32),
        in_axes=(0, 0))(xs, dys)
    dw_mapped = jax.vmap(
        lambda x, dy, sc: gemm.gemm_t(x, dy, None, prologue=Hook(mul_scale, (Side(sc, ("groups", "depth")),)),
                                      out_dtype=jnp.float32),
        in_axes=(0, 0, 0))(xs, dys, mapped_scale)
    ref_dw_shared = jnp.stack([
        gemm.gemm_t(xs[i], dys[i], None, prologue=Hook(mul_scale, (Side(shared_scale, ("groups", "depth")),)),
                    out_dtype=jnp.float32)
        for i in range(b)])
    ref_dw_mapped = jnp.stack([
        gemm.gemm_t(xs[i], dys[i], None,
                    prologue=Hook(mul_scale, (Side(mapped_scale[i], ("groups", "depth")),)),
                    out_dtype=jnp.float32)
        for i in range(b)])
    np.testing.assert_array_equal(np.asarray(dw_shared), np.asarray(ref_dw_shared))
    np.testing.assert_array_equal(np.asarray(dw_mapped), np.asarray(ref_dw_mapped))

    # Unfoldable grouped vmap: forced mosaic runs once a batch element, as its unmapped calls; xla/cutlass
    # route via selection.
    gs = jnp.asarray([32, 32], jnp.int32)
    gw = jnp.asarray(rng.standard_normal((b, 2, k, n)) / np.sqrt(k), jnp.bfloat16)
    with generation.assumed("sm90"):
        with generation.chosen(grouped_matmul="mosaic"):
            def grouped(x, w):
                return gemm.gemm(x, w, gs, out_dtype=jnp.bfloat16, interpret_on_cpu=True)

            mapped = jax.vmap(grouped)(xs, gw)
            each = jnp.stack([grouped(xs[i], gw[i]) for i in range(b)])
        np.testing.assert_array_equal(np.asarray(mapped), np.asarray(each))
        with generation.chosen(grouped_matmul="xla"), generation.routes() as seen:
            jax.jit(jax.vmap(lambda x, w: gemm.gemm(x, w, gs, out_dtype=jnp.bfloat16,
                                                    interpret_on_cpu=True)))(xs, gw)
        assert any(r.kernel == "xla" for r in seen), seen
        if generation.cutlass_built().get("sm90") is None:
            with generation.chosen(grouped_matmul="cutlass"), pytest.raises(selection.KernelRefused):
                jax.jit(jax.vmap(lambda x, w: gemm.gemm(x, w, gs, out_dtype=jnp.bfloat16,
                                                        interpret_on_cpu=True)))(xs, gw)


@lowers("sm90")
def test_vmap_unfolded_named_triton_lowers_for_cuda():
    """An unfoldable 2-batch grouped `gemm` / `gemm_t` lowers natively through forced `triton`
    (`interpret_on_cpu=False`) on CUDA, and through a non-batchable forced `mosaic` or CPU-interpreted
    `triton` once a batch element (row 6104)."""
    from kernel_compile import lowered_for


    b, m, k, n = 2, 64, 64, 64
    xs = jax.ShapeDtypeStruct((b, m, k), jnp.bfloat16)
    gw = jax.ShapeDtypeStruct((b, 2, k, n), jnp.bfloat16)
    dys = jax.ShapeDtypeStruct((b, m, n), jnp.bfloat16)
    gs = jax.ShapeDtypeStruct((2,), jnp.int32)

    fwd = jax.vmap(lambda x, w, s: gemm.gemm(x, w, s, out_dtype=jnp.bfloat16), in_axes=(0, 0, None))
    dw = jax.vmap(lambda x, dy, s: gemm.gemm_t(x, dy, s, out_dtype=jnp.float32), in_axes=(0, 0, None))
    with generation.chosen(grouped_matmul="triton"), generation.routes() as seen_fwd:
        lowered_for(fwd, (xs, gw, gs), "sm90")
    assert any(r.kernel == "triton" for r in seen_fwd), seen_fwd
    with generation.chosen(grouped_matmul="triton"), generation.routes() as seen_dw:
        lowered_for(dw, (xs, dys, gs), "sm90")
    assert any(r.kernel == "triton" for r in seen_dw), seen_dw
    with generation.chosen(grouped_matmul="mosaic"), generation.routes() as seen_mosaic:
        lowered_for(fwd, (xs, gw, gs), "sm90")
    assert any(r.kernel == "mosaic" for r in seen_mosaic), seen_mosaic
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="triton"):
        shaped = jax.eval_shape(
            jax.vmap(lambda x, w, s: gemm.gemm(x, w, s, out_dtype=jnp.bfloat16, interpret_on_cpu=True),
                     in_axes=(0, 0, None)),
            xs, gw, gs)
    assert shaped.shape == (b, m, n)


def _bias_hooked(w, epilogue, x, bias):
    """`x @ w` in float32, `epilogue` adding a `[1, width]` bias side, the template interpreted on a CPU."""
    return gemm.gemm(x, w, epilogue=Hook(epilogue, (Side(bias, (None, "columns")),)), out_dtype=jnp.float32,
                     interpret_on_cpu=True)


def _shaped_bias(acc, b):
    """A bias epilogue branching on its side's shape: `acc + b` for a `[1, width]` side, `acc + 2 b` else."""
    return acc + b.astype(acc.dtype) if b.shape[0] == 1 else acc + 2 * b.astype(acc.dtype)


def test_a_vmapped_dense_products_bias_epilogue_keeps_its_hooks_signature():
    """A batch of dense products with a mapped `[1, width]` bias side (axes `(None, 'columns')`, a Dense
    layer's bias riding the epilogue), its hook branching on its side's shape: unfolded, the hook called at
    its own signature, so values and every gradient are exactly the batch's own over small integers (row
    15221: folded to a groups' side it read another shape)."""
    draw = np.random.default_rng(31)
    x = jnp.asarray(draw.integers(-3, 4, (3, 64, 128)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (128, 64)), jnp.bfloat16)
    bias = jnp.asarray(draw.integers(-3, 4, (3, 1, 64)), jnp.float32)
    dy = jnp.asarray(draw.integers(-3, 4, (3, 64, 64)), jnp.float32)

    hooked = functools.partial(_bias_hooked, w, _shaped_bias)

    def plain(x, bias):
        return jnp.dot(x.astype(jnp.float32), w.astype(jnp.float32)) + bias

    # The template's launch interpreted as a Hopper's, a call a batch element, under strict rank promotion.
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), \
            jax.numpy_rank_promotion("raise"):
        got, pull = jax.vjp(jax.vmap(hooked), x, bias)
        grads = pull(dy)
    want, pull_want = jax.vjp(jax.vmap(plain), x, bias)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    for g_, w_ in zip(grads, pull_want(dy), strict=True):
        np.testing.assert_array_equal(np.asarray(g_, np.float32), np.asarray(w_, np.float32))


def test_a_nested_vmap_over_a_bias_alone_runs_as_its_unmapped_calls():
    """A bias epilogue's product vmapped twice over its bias alone (the inner map folds it into a grouped
    launch's side, the outer maps that grouped call's side), the template named, interpreted as a Hopper's:
    each result its unmapped call's, where the outer map refused the named kernel (`KernelRefused`)."""
    draw = np.random.default_rng(37)
    x = jnp.asarray(draw.integers(-3, 4, (64, 128)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (128, 64)), jnp.bfloat16)
    bias = jnp.asarray(draw.integers(-3, 4, (2, 3, 1, 64)), jnp.float32)

    def hooked(x, bias):
        return gemm.gemm(x, w, epilogue=Hook(lambda acc, b: acc + b, (Side(bias, (None, "columns")),)),
                         out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        nested = jax.vmap(jax.vmap(hooked, in_axes=(None, 0)), in_axes=(None, 0))(x, bias)
        each = jnp.stack([jnp.stack([hooked(x, bias[i, j]) for j in range(3)]) for i in range(2)])
    np.testing.assert_array_equal(np.asarray(nested), np.asarray(each))


def _rows_shaped(acc, b):
    """An epilogue branching on its accumulator's rows: `acc + b` at 64 rows, `acc + 2 b` at any other."""
    return acc + b if acc.shape[0] == 64 else acc + 2 * b


def test_a_vmap_over_rows_and_one_over_a_bias_call_the_hook_at_its_own_rows():
    """A product vmapped over its bias inside and over its rows outside, its epilogue branching on its
    accumulator's rows, the template named, interpreted as a Hopper's: each result its unmapped call's, the
    hook called at the call's own 64 rows alone (row 15226: the outer map folded the batch's rows into 128 and
    took the other branch)."""
    draw = np.random.default_rng(41)
    x = jnp.asarray(draw.integers(-3, 4, (2, 64, 128)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (128, 64)), jnp.bfloat16)
    bias = jnp.asarray(draw.integers(-3, 4, (3, 1, 64)), jnp.float32)

    hooked = functools.partial(_bias_hooked, w, _rows_shaped)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        nested = jax.vmap(jax.vmap(hooked, in_axes=(None, 0)), in_axes=(0, None))(x, bias)
        each = jnp.stack([jnp.stack([hooked(x[i], bias[j]) for j in range(3)]) for i in range(2)])
    np.testing.assert_array_equal(np.asarray(nested), np.asarray(each))


def _scaled_rows(acc, s):
    """An epilogue branching on its accumulator's rows, reading a side of its rows: `acc * s` at 64 rows,
    `acc * 2 s` at any other."""
    return acc * s if acc.shape[0] == 64 else acc * 2 * s


@pytest.mark.parametrize("site", ["epilogue", "prologue"])
def test_a_vmapped_hook_is_called_at_each_calls_own_rows(site):
    """A product vmapped over its rows and a side of its rows, its matrix shared, its hook branching on its
    rows' count: unfolded, the hook called at each call's own 64 rows, so each value and gradient is its
    unmapped call's exactly over small integers (row 15226)."""
    draw = np.random.default_rng(47)
    x = jnp.asarray(draw.integers(-3, 4, (3, 64, 64)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (64, 64)), jnp.bfloat16)
    side = jnp.asarray(draw.integers(-3, 4, (3, 64, 64)), jnp.bfloat16)
    axes = ("rows", "columns") if site == "epilogue" else ("rows", "depth")

    def hooked(x, side):
        return gemm.gemm(x, w, out_dtype=jnp.float32, interpret_on_cpu=True,
                         **{site: Hook(_scaled_rows, (Side(side, axes),))})

    # Its values on the template folded; its gradients' products (fp32 cotangents, which the template
    # refuses) on the route each selects, folded alike.
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        mapped = jax.vmap(hooked)(x, side)
        each = jnp.stack([hooked(x[i], side[i]) for i in range(3)])
    np.testing.assert_array_equal(np.asarray(mapped), np.asarray(each))
    with generation.assumed("sm90"):
        grads = jax.vjp(jax.vmap(hooked), x, side)[1](jnp.ones((3, 64, 64), jnp.float32))
        each_grads = [jax.vjp(hooked, x[i], side[i])[1](jnp.ones((64, 64), jnp.float32)) for i in range(3)]
    for got, want in zip(grads, zip(*each_grads, strict=True), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.stack([np.asarray(g) for g in want]))


def _plus(acc, s):
    return acc + s


def test_a_vmapped_declared_local_hook_folds_with_its_rows_side():
    """A product vmapped over its rows and a side of its rows, its epilogue declared row- and column-local
    (`ColumnLocal(rows_local=True)`, reading no extent): folded into one launch on the template, each value
    its unmapped call's exactly."""
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    draw = np.random.default_rng(53)
    x = jnp.asarray(draw.integers(-3, 4, (3, 64, 64)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (64, 64)), jnp.bfloat16)
    side = jnp.asarray(draw.integers(-3, 4, (3, 64, 64)), jnp.float32)

    def hooked(x, side):
        epilogue = Hook(ColumnLocal(_plus, rows_local=True), (Side(side, ("rows", "columns")),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        mapped = jax.vmap(hooked)(x, side)
        each = jnp.stack([hooked(x[i], side[i]) for i in range(3)])
    np.testing.assert_array_equal(np.asarray(mapped), np.asarray(each))


def test_a_vmapped_call_with_a_shared_row_of_one_side_runs_as_its_calls():
    """A product vmapped over its rows, its matrix and a `[1, width]` side declared on `('rows', 'columns')`
    shared (a row of one, broadcast): each value its unmapped call's, the side never folded as rows."""
    draw = np.random.default_rng(59)
    x = jnp.asarray(draw.integers(-3, 4, (3, 64, 64)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (64, 64)), jnp.bfloat16)
    side = jnp.asarray(draw.integers(-3, 4, (1, 64)), jnp.float32)

    def hooked(x):
        epilogue = Hook(_plus, (Side(side, ("rows", "columns")),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        mapped = jax.vmap(hooked)(x)
        each = jnp.stack([hooked(x[i]) for i in range(3)])
    np.testing.assert_array_equal(np.asarray(mapped), np.asarray(each))


def test_a_hooked_product_mapped_over_its_matrix_then_its_rows_runs_as_its_calls():
    """A hooked product vmapped over its matrices inside and its rows outside, each shared across the other
    map: each value its unmapped call's (a grouped call no portable ragged dot batches over one operand
    alone, mapped a call at a time)."""
    draw = np.random.default_rng(61)
    x = jnp.asarray(draw.integers(-3, 4, (2, 64, 64)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (3, 64, 64)), jnp.bfloat16)

    def hooked(x, w):
        return gemm.gemm(x, w, epilogue=Hook(lambda a: a + 1), out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm90"):
        nested = jax.vmap(jax.vmap(hooked, in_axes=(None, 0)), in_axes=(0, None))(x, w)
        each = jnp.stack([jnp.stack([hooked(x[i], w[j]) for j in range(3)]) for i in range(2)])
    np.testing.assert_array_equal(np.asarray(nested), np.asarray(each))


@pytest.mark.parametrize("kernel", [None, "xla"])
def test_a_declared_local_product_mapped_over_its_matrix_then_its_rows_runs_as_its_calls(kernel):
    """A product with a declared local epilogue vmapped over its matrices inside (folded into a grouped
    call) and its rows outside, each shared across the other map, any kernel named or none: each value its
    unmapped call's (the grouped call mapped a call at a time, whose ragged dot JAX does not batch over one
    operand alone)."""
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    draw = np.random.default_rng(67)
    x = jnp.asarray(draw.integers(-3, 4, (2, 64, 64)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (3, 64, 64)), jnp.bfloat16)

    def hooked(x, w):
        epilogue = Hook(ColumnLocal(lambda a: a + 1, rows_local=True))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel):
        nested = jax.vmap(jax.vmap(hooked, in_axes=(None, 0)), in_axes=(0, None))(x, w)
        each = jnp.stack([jnp.stack([hooked(x[i], w[j]) for j in range(3)]) for i in range(2)])
    np.testing.assert_array_equal(np.asarray(nested), np.asarray(each))
