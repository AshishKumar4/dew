"""A grouped hook runs the public whole-array program, including across an unaligned group boundary."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


def _adds_its_rows_sum(a, b):
    """Column- and row-local: each row plus the sum of its `[1, width]` side's one row."""
    return a + b.sum(0)


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_a_declared_local_hook_reads_its_broadcast_side_at_its_own_shape(route):
    """An epilogue declared row- and column-local (`ColumnLocal(rows_local=True)`, honoured: each row reads
    its own row and the side's one row) summing its `[1, width]` side over its rows: the tiled launch's value
    is XLA's exactly (row 15229: bound as it was, the side reached it spread across a tile's rows, each copy
    summed)."""
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    x = (jnp.arange(72 * 64).reshape(72, 64) % 3).astype(jnp.bfloat16)
    w = jnp.eye(64, dtype=jnp.bfloat16)
    bias = (jnp.arange(64) % 5).astype(jnp.float32)[None, :]

    def product(x, w, bias):
        epilogue = Hook(ColumnLocal(_adds_its_rows_sum, rows_local=True), (Side(bias, (None, "columns")),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        expected = jax.jit(product)(x, w, bias)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul=route):
        actual = jax.jit(product)(x, w, bias)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def _asserts_its_rows(a):
    """An epilogue valid at its call's 72 rows alone."""
    assert a.shape[0] == 72, a.shape
    return a + 1


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_a_keyed_pin_never_traces_a_grouped_epilogue_at_a_tiles_rows(route):
    """A grouped product whose epilogue holds only at its call's 72 rows, a keyed tuning pin in scope (any:
    its lookup keys the launch before the epilogue is bound to a tile): its value XLA's, the hook never
    called at a tile's rows (row 15228: the key traced it at 16)."""
    from dew.nn.kernels import grouped_triton, tuning

    sizes = jnp.array([7, 65], jnp.int32)
    x = (jnp.arange(72 * 64).reshape(72, 64) % 3).astype(jnp.bfloat16)
    w = jnp.stack([jnp.eye(64, dtype=jnp.bfloat16), 2 * jnp.eye(64, dtype=jnp.bfloat16)])

    def product(x, w):
        return gemm.gemm(x, w, sizes, epilogue=Hook(_asserts_its_rows), out_dtype=jnp.float32,
                         interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        expected = jax.jit(product)(x, w)
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul=route),
          tuning.pinned({(grouped_triton.Gmm(), "elsewhere"): 0})):
        actual = jax.jit(product)(x, w)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def _plus_first_row(v):
    """Not row-local: every row reads the first one."""
    return v + v[:1]


def _centred(acc):
    """Not column-local: every column reads its row's largest."""
    return acc - acc.max(axis=1, keepdims=True)


def _small_ints(shape, seed: int):
    return jnp.asarray(np.random.default_rng(seed).integers(-3, 4, shape), jnp.bfloat16)


@pytest.mark.parametrize("route", ["mosaic", "triton"])
@pytest.mark.parametrize("hooked", ["prologue", "epilogue"])
def test_a_hook_reading_another_row_is_xlas_on_a_named_route(hooked, route):
    """A grouped call of groups [7, 65] whose prologue or epilogue reads another row (`v + v[:1]`), the
    template named on an H100 (interpreted): its output and both gradients bitwise XLA's whole program's,
    where a tile computing the hook at its own rows (its group's first row rounded down) gave other rows
    (row 13734)."""
    x, w = _small_ints((72, 64), 3), _small_ints((2, 64, 128), 4)
    sizes = jnp.asarray([7, 65], jnp.int32)
    cotangent = jnp.asarray(np.random.default_rng(5).integers(-2, 3, (72, 128)), jnp.float32)

    def loss(x, w):
        out = gemm.gemm(x, w, sizes, out_dtype=jnp.float32, interpret_on_cpu=True,
                        **{hooked: Hook(_plus_first_row, ())})
        return jnp.sum(out * cotangent), out

    results = {}
    for name in (route, "xla"):
        with generation.assumed("sm90"), generation.chosen(grouped_matmul=name):
            results[name] = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(x, w)
    for got, want in zip(jax.tree.leaves(results[route]), jax.tree.leaves(results["xla"]), strict=True):
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_a_dense_epilogue_reducing_across_its_columns_is_xlas_on_a_named_route(route):
    """A dense 192 x 64 product of 384 columns whose epilogue subtracts each row's largest
    (`acc - acc.max(axis=1)`), the template named on an H100 (interpreted): its output and both gradients
    bitwise XLA's, where its column tiles each took their own largest (49152 of 73728 entries apart,
    row 15063)."""
    x, w = _small_ints((192, 64), 1), _small_ints((64, 384), 2)
    cotangent = jnp.asarray(np.random.default_rng(6).integers(-2, 3, (192, 384)), jnp.float32)

    def loss(x, w):
        out = gemm.gemm(x, w, None, epilogue=Hook(_centred, ()), out_dtype=jnp.float32, interpret_on_cpu=True)
        return jnp.sum(out * cotangent), out

    results = {}
    for name in (route, "xla"):
        with generation.assumed("sm90"), generation.chosen(grouped_matmul=name):
            results[name] = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)(x, w)
    for got, want in zip(jax.tree.leaves(results[route]), jax.tree.leaves(results["xla"]), strict=True):
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))
