"""The GEMM template's per-group side operands (`axes.GROUPS`, kernel-templates.md Appendix C row 10):
epilogue bias and prologue scale read at each tile's group; sides of a zero-row product (row 7610)."""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import generations
from reference_error import assert_as_exact
from test_gemm_template import ROUTED, ROWS, SEEDS, SIZES, WIDTH, _draw, biased_row

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.hooks import Hook, Side


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_a_per_group_side_operand_and_its_gradient_hold_check_1(generation_name):
    """`Side` on `('groups', 'columns')`, an expert's bias (kernel-templates.md §3, Appendix C row 10),
    its gradient a sum over each group's rows; the side operand's groups axis was refused (row 3642)."""
    sizes = jnp.asarray(SIZES)

    def draw(seed):
        x, w, *_ = _draw(seed)
        rng = np.random.default_rng(seed + 3000)
        return x, w, jnp.asarray(rng.normal(size=(len(SIZES), WIDTH)), jnp.float32)

    def dew(x, w, b):
        def loss(b):
            # The groups axis reaches the hook as rows: each row's tile of its group's bias.
            out = gemm.gemm(x, w, sizes, epilogue=Hook(biased_row, (Side(b, ("groups", "columns")),)),
                            out_dtype=jnp.float32,
                                interpret_on_cpu=True)
            return jnp.sum(out[:ROUTED] ** 2), out
        (_, out), grad = jax.value_and_grad(loss, has_aux=True)(b)
        return out[:ROUTED], grad

    def plain(x, w, b, wide=jnp.float32):
        def loss(b):
            # The matrix in the rows' dtype, as the template multiplies it.
            matrix = w.astype(x.dtype).astype(wide)
            product = jax.lax.ragged_dot(x.astype(wide), matrix, sizes, preferred_element_type=wide)
            out = product + jnp.repeat(b.astype(wide), sizes, axis=0, total_repeat_length=ROWS)
            return jnp.sum(out[:ROUTED] ** 2), out
        (_, out), grad = jax.value_and_grad(loss, has_aux=True)(b)
        return out[:ROUTED], grad

    with generation.assumed(generation_name):
        assert_as_exact(jax.jit(dew), jax.jit(plain), draw, "a per-group bias", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("whole", [False, True], ids=["singleton", "whole"])
def test_a_sharded_product_reads_the_live_side_at_its_logical_shape(whole):
    """Plan on abstract local operands, then run each shard's rows and pull its gradient back.
    Only the second entry of a whole table and the singleton bias contribute to the result."""
    from generation_support import rime_routes
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.nn.kernels._gemm.hooks import ColumnLocal

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,))
    rows = jnp.arange(256 * 128, dtype=jnp.int32).reshape(256, 128) % 7
    matrix = jnp.eye(128, dtype=jnp.bfloat16)
    table = jnp.broadcast_to(jnp.asarray([[1.0], [3.0]], jnp.float32), (2, 128))

    def project(x, w, side):
        if whole:
            hook = Hook(ColumnLocal(lambda acc, t: acc + t[1], rows_local=True),
                        (Side(side, ("whole", "columns")),))
        else:
            def biased(acc, first, second):
                return acc + (second if second.shape == (1, 128) and acc.shape == (256, 128) else first)

            hook = Hook(biased, (Side(side[:1], (None, "columns")), Side(side[1:], (None, "columns"))))
        result = gemm.gemm(x, w, epilogue=hook, out_dtype=jnp.bfloat16, interpret_on_cpu=True)
        return result.astype(jnp.float32).sum(), result

    with jax.set_mesh(mesh), rime_routes("sm90"), generation.chosen(grouped_matmul="rime"):
        split = NamedSharding(mesh, P("data", None))
        shared = NamedSharding(mesh, P())
        step = jax.jit(jax.value_and_grad(project, argnums=(0, 2), has_aux=True))
        (_, result), (gradient, table_gradient) = step(
            jax.device_put(rows.astype(jnp.bfloat16), split),
            jax.device_put(matrix, shared), jax.device_put(table, shared))
    np.testing.assert_array_equal(result, np.asarray(rows) + 3)
    np.testing.assert_array_equal(gradient, np.ones(rows.shape))
    np.testing.assert_array_equal(table_gradient, np.broadcast_to([[0.0], [256.0]], table.shape))
