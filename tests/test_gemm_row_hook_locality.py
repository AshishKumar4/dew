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
