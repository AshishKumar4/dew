"""A GEMM over vmapped operands (`gemm.gemm` under `jax.vmap`): its batch dimensions folded into one
launch's groups, its singleton-group sides and named kernel kept, and an unfolded call's named kernel
lowered."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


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
