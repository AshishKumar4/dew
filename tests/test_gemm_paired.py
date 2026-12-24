"""`gemm.gemm`'s `paired` (two same-shape matrices times the same rows in one launch): its check 1
against the two products combined; the hooked cases it shares are test_gemm_template's."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import generations
from map_judge import marked_seeds
from reference_error import assert_as_exact, with_gradients
from test_gemm_template import SEEDS, _rounded_through

from dew.nn.kernels import gemm, generation, grouped_launch, xla_products
from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling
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


CHAINED = (256, 128, 128)
"""A query's, a key's and a value's widths: an input gradient's three products, chained end to end."""

FEATURES = 256
"""Their rows' width, the input gradient's: a tile chaining three products holds its replay's tile, a
quarter of its columns and whole column units (`grouped_matmul.MosaicGmm._replays`), at 256 columns."""


def _chained_overflow(dtype=jnp.bfloat16) -> tuple:
    """Host arrays (a GPU tier's prepare computes on no device); each product's sums and the total
    (2^127) fit float32; one running sum over the joined contraction hits 2^128 at the key's first step."""
    big = 2.0 ** 63
    matrices = [np.zeros((FEATURES, width), np.float32) for width in CHAINED]
    matrices[2][0, [0, 1]] = big
    matrices[1][0, [0, 1]], matrices[1][0, [64, 65]] = big, -big
    cotangents = [np.zeros((128, width), np.float32) for width in CHAINED]
    for cotangent in cotangents[1:]:
        cotangent[:, [0, 1, 64, 65]] = big
    return (np.zeros((128, FEATURES), dtype), tuple(each.astype(dtype) for each in matrices),
            tuple(each.astype(dtype) for each in cotangents))


def test_a_ping_pong_chained_launch_flags_its_tiles():
    """`Tiles.pingpong` (each consumer a whole tile in turn): the one finishing consumer writes the tile's
    one flag (`Tiles.sharing`); flags written by consumer left a tile's other slot unwritten."""
    _, matrices, cotangents = _chained_overflow(jnp.float32)
    products = [(np.asarray(d), np.asarray(w)[None]) for d, w in zip(cotangents[::-1], matrices[::-1],
                                                                       strict=True)]
    pingpong = tiling.Tiles(64, 256, 64, 3, 1, warpgroups=2, family="wgmma", pingpong=True)
    got = _chained_launch(products, None, jnp.bfloat16, tiles=pingpong)
    expected = _plain_sum(products, None, jnp.bfloat16)
    assert expected[0, 0] == 2.0 ** 127 and not expected[:, 1:].any()
    np.testing.assert_array_equal(got, expected)


def _chained_call(products: list, sizes, dtype, tiles=None, *, interpret=grouped_launch.INTERPRETED,
                  multiprocessors: int = 4) -> tuple[Callable, tuple]:
    """The `mosaic_gpu.gmm` `chained` launch and its operands, pair by pair, the first the call's own;
    at the default tile three products' replay a quarter, whole column units (`chained.replay_tile`)."""
    tiles = tiles or tiling.Tiles(128, 256, 64, 2, 1, warpgroups=2, family="wgmma")
    group_sizes = None if sizes is None else jnp.asarray(sizes, jnp.int32)

    def launch(*operands):
        (d, w), *rest = zip(operands[0::2], operands[1::2], strict=True)
        return mosaic_gpu.gmm(d, w, group_sizes, tiles=tiles, transpose_rhs=True, out_dtype=dtype,
                              multiprocessors=multiprocessors, interpret=interpret, dense=sizes is None,
                              chained=tuple(rest))

    return launch, tuple(each if isinstance(each, jax.ShapeDtypeStruct) else jnp.asarray(each, dtype)
                         for pair in products for each in pair)


def _chained_launch(products: list, sizes, dtype, generation_name: str = "sm90", tiles=None) -> np.ndarray:
    """`_chained_call`'s launch run on its operands as `generation_name` runs it, its output."""
    launch, operands = _chained_call(products, sizes, dtype, tiles)
    with generation.assumed(generation_name):
        return np.asarray(launch(*operands), np.float32)


def _plain_sum(products: list, sizes, dtype) -> np.ndarray:
    """The plain program's chained sum: each product's float32 sum over its own depth (its group's matrix
    at each row), added in order, rounded once to `dtype`."""
    rows = products[0][0].shape[0]
    group_of = np.zeros(rows, int) if sizes is None else np.repeat(np.arange(len(sizes)), sizes)
    with np.errstate(invalid="ignore", over="ignore"):
        total = None
        for d, w in products:
            d32 = np.asarray(jnp.asarray(d, dtype), np.float32)
            w32 = np.asarray(jnp.asarray(w, dtype), np.float32)
            product = np.einsum("rw,rfw->rf", d32, w32[group_of], dtype=np.float32)
            total = product if total is None else total + product
    return np.asarray(jnp.asarray(total).astype(dtype), np.float32)


@pytest.mark.parametrize("sizes", [(64, 64), (128,)], ids=["two-groups-one-tile", "one-group-unused-entry"])
def test_a_flagged_tile_is_its_own_whatever_shares_its_rows(sizes):
    """`chained.flag_row`, a flag per table entry: one per row tile let the finite tile's clear it.
    The finite tile a second group's at the same row tile, or the table's unused entry finishing zeros."""
    _, matrices, cotangents = _chained_overflow(jnp.float32)
    products = []
    for d, w in zip(cotangents, matrices, strict=True):
        rows = np.zeros((128, w.shape[1]), np.float32)
        rows[:64] = np.asarray(d)[:64]
        products.append((rows, np.stack([np.asarray(w)] * len(sizes))))
    products = products[::-1]  # the transpose order: the value's first
    got = _chained_launch(products, sizes, jnp.float32)
    expected = _plain_sum(products, sizes, jnp.float32)
    assert expected[0, 0] == 2.0 ** 127 and np.isfinite(expected).all()
    np.testing.assert_array_equal(got, expected)


def test_a_chained_sum_overflowing_its_output_dtype_is_walked_again():
    """`_chained_launch` flags a tile by the value it stores, not its fp32 sum: the joined sum ends at
    65536 (2^30 + 65504 rounds to 2^30 + 65536), finite in fp32 but an fp16 infinity once stored."""
    products = [(np.zeros((128, width), np.float32), np.zeros((1, FEATURES, width), np.float32))
                for width in (64, 128, 64)]
    products[0][0][0, 0], products[0][1][0, 0, 0] = 65504.0, 1.0
    products[1][0][0, [0, 64]] = 2.0 ** 15
    products[1][1][0, 0, 0], products[1][1][0, 0, 64] = 2.0 ** 15, -2.0 ** 15
    got = _chained_launch(products, None, jnp.float16)
    expected = _plain_sum(products, None, jnp.float16)
    assert expected[0, 0] == 65504.0 and np.isfinite(expected).all()
    np.testing.assert_array_equal(got, expected)


def test_a_chained_launchs_bounded_walk_states_its_common_walk():
    """`chained.guarded_walk`: only tiles its flagged walk flags, a running sum gone non-finite (rare).
    Row 15428: a short replay stated a chained product's whole FLOP count, which XLA's scheduler read;
    data-flagged tiles are no count: the replay's work `instrumentation.UNSIZED`, not an exact zero."""
    from jax.core import ShapedArray

    from dew._rime.facts import stored
    from dew.nn import programs
    from dew.telemetry.instrumentation import hlo_flops

    products = [(jax.ShapeDtypeStruct((1024, width), jnp.bfloat16),
                 jax.ShapeDtypeStruct((2, FEATURES, width), jnp.bfloat16)) for width in CHAINED]
    launch, operands = _chained_call(products, (512, 512), jnp.bfloat16, interpret=False)
    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(launch)(*operands)
    launches = {equation.params["name"]: equation for equation in programs.equations(traced.jaxpr)
                if "cost_estimate" in equation.params}
    flagged, bounded = (launches[name].params["cost_estimate"] for name in (tiling.GMM, tiling.GUARDED_GMM))
    assert flagged.flops > 0 and bounded.flops == 0
    read = [aval for aval in (var.aval for var in launches[tiling.GUARDED_GMM].invars)
            if isinstance(aval, ShapedArray) and aval.dtype == jnp.int32]
    assert bounded.bytes_accessed == stored(*read) < flagged.bytes_accessed
    with generation.assumed("sm90"):
        module = jax.jit(launch).trace(*operands).lower(lowering_platforms=("cuda",)).as_text(dialect="hlo")
    counted = hlo_flops(module)
    assert counted is not None and (counted.unsized, counted.hardware) == (1, flagged.flops)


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


