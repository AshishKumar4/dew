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


@jax.custom_jvp
def _doubled(b):
    return 2 * b


@_doubled.defjvp
def _doubled_jvp(primals, tangents):
    (b,), (db,) = primals, tangents
    return 2 * b, 2 * db


@jax.custom_jvp
def _tripled(acc):
    return 3 * acc


@_tripled.defjvp
def _tripled_jvp(primals, tangents):
    (acc,), (d_acc,) = primals, tangents
    return 3 * acc, 3 * d_acc


SIDE_EPILOGUES = {
    "summed over its rows": (lambda acc, b: acc + b.sum(axis=0), 2.0),
    "branching on its shape": (lambda acc, b: acc + b if b.shape[0] == 1 else acc + 2 * b, 2.0),
    "of a custom derivative": (lambda acc, b: acc + _doubled(b), 4.0),
}
"""Epilogues of a `[1, width]` side: spread to every row, its sum took every row's copy (row 15193),
a re-call with it spread to every row took the other shape branch (row 15207); a staged replay of
`jax.custom_jvp` bound its equations without their parameters (row 15222)."""


@pytest.mark.parametrize("epilogue", SIDE_EPILOGUES)
def test_a_side_an_epilogue_reads_keeps_its_own_gradient(epilogue):
    """`SIDE_EPILOGUES`: the reverse pass differentiates the program its forward ran, by JAX at the
    hook's own signature, the side never given it at another shape; each column's cotangents read once."""
    read, expected = SIDE_EPILOGUES[epilogue]
    x = jnp.ones((2, 8), jnp.float32)
    w = jnp.ones((8, 4), jnp.float32)
    bias = jnp.zeros((1, 4), jnp.float32)

    def hooked(bias):
        return gemm.gemm(x, w, epilogue=Hook(read, (Side(bias, (None, 'columns')),)), out_dtype=jnp.float32)

    (got,) = jax.vjp(hooked, bias)[1](jnp.ones((2, 4), jnp.float32))
    np.testing.assert_array_equal(np.asarray(got), np.full((1, 4), expected, np.float32))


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


def test_an_epilogue_of_a_custom_derivative_on_its_accumulator_differentiates_both_paths():
    """`jax.custom_jvp` (`_tripled`) on the epilogue's accumulator: the rows' and matrix's gradients
    through the accumulator's path, the side's through its own (row 15227)."""
    draw = np.random.default_rng(43)
    x = jnp.asarray(draw.integers(-3, 4, (64, 32)), jnp.float32)
    w = jnp.asarray(draw.integers(-3, 4, (32, 16)), jnp.float32)
    bias = jnp.asarray(draw.integers(-3, 4, (1, 16)), jnp.float32)
    dy = jnp.asarray(draw.integers(-3, 4, (64, 16)), jnp.float32)

    def hooked(x, w, bias):
        epilogue = Hook(lambda acc, b: _tripled(acc) + b, (Side(bias, (None, 'columns')),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32)

    def plain(x, w, bias):
        return 3 * (x @ w) + bias

    got = jax.vjp(hooked, x, w, bias)[1](dy)
    want = jax.vjp(plain, x, w, bias)[1](dy)
    for each, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(each), np.asarray(expected))


def _first_table_centred(acc, tables):
    """A hook adding its first table to each row and taking off the row's largest value: a hook reading its
    whole row, which no fragment of its columns computes."""
    out = acc + tables[0]
    return out - jnp.max(out, axis=-1, keepdims=True)


def test_a_hook_reading_a_whole_side_and_its_whole_row_runs_as_its_program():
    """A grouped product's hook adding its packed tables' first entry (`Side(tables, ('whole', 'columns'))`)
    and taking off each row's largest value (`_first_table_centred`), declaring nothing, on a B200 whose call
    names XLA's program: exactly the plain program's output, its scattered column sums and their pullback
    (row 18021)."""
    from dew.nn.kernels._gemm import hooks, quantized

    draw = np.random.default_rng(18021)
    x = jnp.asarray(draw.integers(-2, 3, (256, 64)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-2, 3, (2, 64, 128)), jnp.bfloat16)
    tables = jnp.asarray(draw.integers(-3, 4, (6, 128)), jnp.float32)
    sizes = jnp.asarray([100, 156], jnp.int32)
    hook = Hook(_first_table_centred, (Side(tables, ("whole", "columns")),))
    summed = hooks.StatedEpilogue(_first_table_centred, out_forms=(
        quantized.Form(32, transposed=True, summed=True),))
    order = jnp.asarray(draw.permutation(256), jnp.int32)

    def reduced(lhs):
        return gemm.gemm(lhs, w, sizes, epilogue=Hook(summed, hook.sides), out_dtype=jnp.float32,
                         scatter=order, interpret_on_cpu=True)

    with generation.assumed("sm100"), generation.chosen(grouped_matmul="xla"):
        got = gemm.gemm(x, w, sizes, epilogue=hook, out_dtype=jnp.float32, interpret_on_cpu=True)
        partials, pull = jax.vjp(reduced, x)
        weights = jnp.asarray(draw.integers(-2, 3, (4, 256)), jnp.float32)
        (dx,) = pull(weights)
    acc = jax.lax.ragged_dot(x.astype(jnp.float32), w.astype(jnp.float32), sizes)
    expected = np.asarray(_first_table_centred(acc, tuple(tables)))
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(partials[:, order], expected.reshape(256, 4, 32).sum(axis=-1).T)

    def reference(lhs):
        full = jax.lax.ragged_dot(lhs.astype(jnp.float32), w.astype(jnp.float32), sizes)
        terms = _first_table_centred(full, tuple(tables)).reshape(256, 4, 32)
        return jnp.sum(terms.sum(-1) * weights[:, order].T)

    np.testing.assert_array_equal(dx, jax.grad(reference)(x))
