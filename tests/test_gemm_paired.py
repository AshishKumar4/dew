"""`gemm.gemm`'s `paired` (two same-shape matrices times the same rows in one launch): its check 1
against the two products combined; the hooked cases it shares are test_gemm_template's."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import generations
from map_judge import marked_seeds
from reference_error import assert_as_exact, with_gradients
from test_gemm_template import SEEDS, _rounded_through

from dew.nn.kernels import gemm, generation, xla_products
from dew.nn.kernels.templates.hooks import Hook


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_a_paired_products_epilogue_reads_its_fp32_accumulators_in_every_mode(generation_name):
    """`gemm.gemm`'s paired epilogue, whole on warpgroup MMA or apart on mma.sync: derivatives of one
    function, the composed program's (check 1)."""
    rows, depth, width = 136, 128, 256
    sizes = jnp.asarray([70, 66], jnp.int32)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(rows, depth)), jnp.float32),
                *(jnp.asarray(rng.normal(size=(2, depth, width)) / 8, jnp.float32) for _ in range(2)),
                jnp.asarray(rng.normal(size=(rows, width)), jnp.float32))

    def dew(x, gate, up):
        return gemm.gemm(x, gate, sizes, paired=up, epilogue=Hook(lambda g, u: g * u), compute=jnp.bfloat16,
                             out_dtype=jnp.float32, precision="default", interpret_on_cpu=True)

    def plain(x, gate, up, dtype=jnp.bfloat16):
        g, u = (xla_products.portable_projection(x, matrix, sizes, dtype, "default",
                                                   out_dtype=jnp.promote_types(dtype, jnp.float32))
                for matrix in (gate, up))
        return g * u

    def tangent(f):
        """`f`'s forward-mode tangent along the drawn direction (the cotangent's draw, the rows')."""
        return lambda x, gate, up, direction: jax.jvp(f, (x, gate, up),
                                                      (direction[:, :depth], gate, up))[1]

    def truth(x, gate, up):
        # The law's operands rounded to the compute dtype, everything after them exact.
        return plain(*(_rounded_through(array, jnp.bfloat16) for array in (x, gate, up)), dtype=jnp.float64)

    with generation.assumed(generation_name):
        assert_as_exact(with_gradients(dew), jax.jit(with_gradients(plain)), draw,
                        f"paired epilogue's gradients ({generation_name})", seeds=SEEDS,
                        truth_fn=with_gradients(truth))
        assert_as_exact(tangent(dew), jax.jit(tangent(plain)), draw,
                        f"paired epilogue's tangent ({generation_name})", seeds=SEEDS,
                        truth_fn=tangent(truth))


WIDTHS = (512, 128, 128)
"""A query's, a key's and a value's widths: matrices side by side, the first several column tiles."""


def _side_by_side_draw(dense: bool, depth: int, sizes: tuple):
    """A draw of bf16 rows, matrices of `WIDTHS` (one group where `dense`), and fp32 cotangents."""
    groups = 1 if dense else len(sizes)
    rows = sum(sizes)

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 2 + 2 * len(WIDTHS))
        matrices = tuple((jax.random.normal(key, (groups, depth, width)) / np.sqrt(depth)).astype(
            jnp.bfloat16) for key, width in zip(keys[2:2 + len(WIDTHS)], WIDTHS, strict=True))
        cotangents = tuple(jax.random.normal(key, (rows, width), jnp.float32)
                           for key, width in zip(keys[2 + len(WIDTHS):], WIDTHS, strict=True))
        return jax.random.normal(keys[0], (rows, depth)).astype(jnp.bfloat16), matrices, cotangents

    return draw


def _apart(rows, matrices, sizes: tuple, dense: bool):
    """Each matrix's product with its group's rows in XLA (`[groups, depth, width]` matrices), fp32 out of
    16-bit products, float64 out of float64's."""
    out = jnp.promote_types(rows.dtype, jnp.float32)
    if dense:
        return tuple(jnp.dot(rows, matrix[0], preferred_element_type=out) for matrix in matrices)
    hot = jax.nn.one_hot(np.repeat(np.arange(len(sizes)), sizes), len(sizes), dtype=out)
    return tuple(jnp.einsum("rg,rk,gkn->rn", hot, rows.astype(out), matrix.astype(out))
                 for matrix in matrices)


@pytest.mark.check1_shards(seeds=8, per_task=4)
@pytest.mark.parametrize("dense", [True, False], ids=["dense", "grouped"])
def test_projections_side_by_side_are_on_par_with_their_gradients(dense, request):
    """`gemm.gemm` with `beside` (row 6794): depth 200, which no step divides, pads each matrix; the
    rows' gradient chains the three cotangents' products in one accumulator.
    Draws run in map tasks of 4: the grouped template's in one ran past the group target (row 12637)."""
    sizes = (200,) if dense else (70, 0, 130)
    group_sizes = None if dense else jnp.asarray(sizes, jnp.int32)
    draw = _side_by_side_draw(dense, 200, sizes)

    def together(rows, matrices):
        first, *beside = (matrix[0] for matrix in matrices) if dense else matrices
        return gemm.gemm(rows, first, group_sizes, beside=tuple(beside), out_dtype=jnp.float32)

    def through(rows, matrices, cotangents):
        with generation.chosen(grouped_matmul="xla"):
            return with_gradients(together)(rows, matrices, cotangents)

    def apart(rows, matrices, cotangents):
        return with_gradients(lambda rows, matrices: _apart(rows, matrices, sizes, dense))(rows, matrices,
                                                                                            cotangents)

    assert_as_exact(jax.jit(through), jax.jit(apart), draw, "projections side by side",
                    seeds=marked_seeds(request))


def test_a_vmapped_grouped_pairs_kernel_gradients_take_each_batches_own_groups():
    """`gemm_route.kernel_gradients_beside`: the group sizes an operand beside the cotangents, never a
    constant a batching rule lifts (sizes per batch, as a pipeline stage's)."""
    draw = np.random.default_rng(1959)
    x = jnp.asarray(draw.integers(-2, 3, (3, 16, 8)), jnp.float32)
    gate, up = (jnp.asarray(draw.integers(-2, 3, (3, 2, 8, 4)), jnp.float32) for _ in range(2))
    sizes = jnp.asarray([[16, 0], [5, 11], [9, 7]], jnp.int32)
    cotangents = tuple(jnp.asarray(draw.integers(-2, 3, (3, 16, 4)), jnp.float32) for _ in range(2))

    def gradients(x, gate, up, sizes, d_gate, d_up):
        _, pull = jax.vjp(lambda x, gate, up: gemm.gemm(x, gate, sizes, paired=up, out_dtype=jnp.float32,
                                                       out_dtypes=(jnp.float32,) * 2), x, gate, up)
        return pull((d_gate, d_up))[1:]

    got = jax.vmap(gradients)(x, gate, up, sizes, *cotangents)
    for batch in range(3):
        want = gradients(x[batch], gate[batch], up[batch], sizes[batch],
                         *(each[batch] for each in cotangents))
        for found, expected in zip(got, want, strict=True):
            np.testing.assert_array_equal(np.asarray(found[batch]), np.asarray(expected))


