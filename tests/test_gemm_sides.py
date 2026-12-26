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
from dew.nn.kernels.templates.hooks import Hook, Side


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

    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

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


def test_an_epilogue_permuting_a_square_accumulator_preserves_its_transpose():
    """A permutation in lax.reshape moves entries even when the two dimensions have the same size."""
    from generation_support import rime_routes

    x = jnp.arange(128 * 128, dtype=jnp.int32).reshape(128, 128).astype(jnp.bfloat16)
    matrix = jnp.eye(128, dtype=x.dtype)
    transposed = Hook(lambda acc: jax.lax.reshape(acc, acc.shape, dimensions=(1, 0)))
    with rime_routes("sm90"):
        actual = gemm.gemm(x, matrix, epilogue=transposed, out_dtype=x.dtype, interpret_on_cpu=True)
    np.testing.assert_array_equal(actual, x.T)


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


def test_specs_carrying_unreduced_or_reduced_axes_keep_them_through_the_sharding_helpers():
    """`sharding` helpers handle Explicit `PartitionSpec`s carrying non-empty `unreduced` or `reduced` axes
    without raising on `*spec` unpacking (row 17929), and preserve `unreduced`, `reduced` and
    `unreduced_kind`."""
    from dew.nn import sharding

    P = jax.sharding.PartitionSpec
    assert sharding.spec_partitions(P("seq", unreduced={"data"}), 3) == ("seq", None, None)
    assert sharding.spec_partitions(P(None, "seq", reduced={"data"}), 2) == (None, "seq")
    _check_sharding_reduction_metadata_preserved(jnp.float32)


def _check_sharding_reduction_metadata_preserved(f32) -> None:
    """`leading_row`, `whole_along`, `on_shards`, and `gathered_over` preserve `reduced`, `unreduced`, and
    `unreduced_kind` on unrelated axes when updating Explicit `PartitionSpec` partitions (row 17929)."""
    from dew.nn import sharding
    from dew.nn.kernels.generation import compile_only_gpus

    P = jax.sharding.PartitionSpec
    ax = jax.sharding.AxisType.Explicit
    uk_max = jax.sharding.UnreducedKind.max
    mesh2x2 = jax.sharding.Mesh(np.asarray(compile_only_gpus("sm90", 4)).reshape(2, 2), ("seq", "data"),
                                axis_types=(ax, ax))
    mesh3 = jax.sharding.Mesh(np.asarray(compile_only_gpus("sm90", 8)).reshape(2, 2, 2),
                              ("fsdp", "seq", "data"), axis_types=(ax, ax, ax))
    with jax.set_mesh(mesh2x2):
        max_spec = P("seq", None, unreduced={"data"}, unreduced_kind=uk_max)
        stacked_spec = P(None, "seq", None, unreduced={"data"}, unreduced_kind=uk_max)
        a_max = jax.ShapeDtypeStruct((4, 8), f32, sharding=jax.sharding.NamedSharding(mesh2x2, max_spec))
        a_stacked = jax.ShapeDtypeStruct((2, 4, 8), f32,
                                         sharding=jax.sharding.NamedSharding(mesh2x2, stacked_spec))
        lead_out = jax.eval_shape(lambda v: sharding.leading_row(v, (0,)), a_stacked)
        assert lead_out.sharding.spec == max_spec, lead_out
        whole_out = jax.eval_shape(lambda v: sharding.whole_along(v, 0), a_max)
        assert whole_out.sharding.spec == P(None, None, unreduced={"data"}, unreduced_kind=uk_max), whole_out
        shards_out = jax.eval_shape(lambda v: sharding.on_shards(lambda s: s, max_spec, (v,)), a_max)
        assert shards_out.sharding.spec == max_spec, shards_out
    with jax.set_mesh(mesh3):
        w_spec = P(("fsdp", "seq"), None, unreduced={"data"}, unreduced_kind=uk_max)
        w_arr = jax.ShapeDtypeStruct((8, 8), f32, sharding=jax.sharding.NamedSharding(mesh3, w_spec))
        gath_out = jax.eval_shape(lambda v: sharding.gathered_over(v, w_spec, "fsdp"), w_arr)
        assert gath_out.sharding.spec == P("seq", None, reduced={"fsdp"}, unreduced={"data"},
                                           unreduced_kind=uk_max), gath_out
    _check_reduced_spec_consumers(f32, mesh2x2)


def _check_reduced_spec_consumers(f32, mesh2x2) -> None:
    """Attention, recurrence, scatter and Mamba spec readers handle `PartitionSpec` with non-empty
    `reduced`/`unreduced` via `spec_partitions`/`with_partitions` without crashing or dropping reduction
    metadata on unrelated axes (row 17983)."""
    from dew.nn import attention_masks, scatter, sharding
    from dew.nn.kernels import recurrence_inner, recurrence_mainloop
    from dew.nn.mixers import mamba

    P = jax.sharding.PartitionSpec
    NS = jax.sharding.NamedSharding
    with jax.set_mesh(mesh2x2):
        # 1. attention_masks.whole_beside gathers query's sequence split while preserving reduced metadata.
        q_spec = P(None, "seq", None, None, reduced={"data"})
        q_arr = jax.ShapeDtypeStruct((2, 4, 2, 4), f32, sharding=NS(mesh2x2, q_spec))
        k_arr = jax.ShapeDtypeStruct((2, 4, 2, 4), f32, sharding=NS(mesh2x2, q_spec))
        whole_k = jax.eval_shape(lambda q, k: attention_masks.whole_beside(q, k), q_arr, k_arr)
        assert whole_k.sharding.spec == P(None, None, None, None, reduced={"data"}), whole_k

        # 2. sharding.rows_like, recurrence_mainloop._mapped_alike, and _rows_local preserve reduced metadata.
        rec_spec = P("seq", None, None, None, reduced={"data"})
        rec_arr = jax.ShapeDtypeStruct((2, 2, 2, 4), f32, sharding=NS(mesh2x2, rec_spec))
        rep_arr = jax.ShapeDtypeStruct((2, 2, 2, 4), f32, sharding=NS(mesh2x2, P()))
        red_rep = jax.ShapeDtypeStruct((2, 2, 2, 4), f32, sharding=NS(mesh2x2, P(reduced={"data"})))
        rows_out = jax.eval_shape(lambda x, like: sharding.rows_like(x, like), red_rep, rec_arr)
        assert rows_out.sharding.spec == rec_spec, rows_out
        mapped_red, mapped_rep = jax.eval_shape(
            lambda a, b: recurrence_mainloop._mapped_alike((a, b)), rec_arr, rep_arr)
        assert mapped_red.sharding.spec == rec_spec, mapped_red
        assert mapped_rep.sharding.spec == P("seq", None, None, None), mapped_rep
        row_out = jax.eval_shape(
            lambda a: recurrence_mainloop._rows_local(lambda x, y: x, a)(a, a), rec_arr)
        assert row_out.sharding.spec == rec_spec, row_out

        # 3. recurrence_inner.placed_alike preserves reduced metadata on operands.
        aff_arr = jax.ShapeDtypeStruct((2, 1, 4), f32, sharding=NS(mesh2x2, P()))
        (aff_out,), (op_red, op_rep) = jax.eval_shape(
            lambda af, a, b: recurrence_inner.placed_alike((af,), a, b), aff_arr, rec_arr, rep_arr)
        assert aff_out.sharding.spec == P(None, None, None), aff_out
        assert op_red.sharding.spec == rec_spec and op_rep.sharding.spec == P("seq", None, None, None)

        # 4. mamba._readout aligns C's spread with reduced states without raw spec unpacking.
        c_spec = P("seq", None, None, reduced={"data"})
        st_arr = jax.ShapeDtypeStruct((2, 4, 4, 2), f32, sharding=NS(mesh2x2, rec_spec))
        c_arr = jax.ShapeDtypeStruct((2, 4, 2), f32, sharding=NS(mesh2x2, c_spec))
        read_out = jax.eval_shape(lambda st, c: mamba._readout(4, st, c), st_arr, c_arr)
        assert read_out.sharding.spec == P("seq", None, None), read_out

        # 5. scatter.token_placed preserves reduced metadata on values.
        like3 = jax.ShapeDtypeStruct((2, 4, 4), f32, sharding=NS(mesh2x2, P("seq", None, None)))
        val3 = jax.ShapeDtypeStruct(
            (2, 4, 4), f32, sharding=NS(mesh2x2, P(None, None, None, reduced={"data"})))
        placed3 = jax.eval_shape(lambda v, like: scatter.token_placed(v, like), val3, like3)
        assert placed3.sharding.spec == P("seq", None, None, reduced={"data"}), placed3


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
    from dew.nn.kernels.templates.gemm import hooks, quantized

    draw = np.random.default_rng(18021)
    x = jnp.asarray(draw.integers(-2, 3, (256, 64)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-2, 3, (2, 64, 128)), jnp.bfloat16)
    tables = jnp.asarray(draw.integers(-3, 4, (6, 128)), jnp.float32)
    sizes = jnp.asarray([100, 156], jnp.int32)
    hook = Hook(_first_table_centred, (Side(tables, ("whole", "columns")),))
    summed = hooks.StatedEpilogue(_first_table_centred, (), out_forms=(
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


