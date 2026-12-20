"""`gemm.gemm`'s `paired` (two same-shape matrices times the same rows in one launch): its check 1
against the two products combined; the hooked cases it shares are test_gemm_template's."""

import contextlib
import functools
import itertools
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import generations, runs
from map_judge import marked_seeds
from reference_error import ahead_arm, assert_as_exact, with_gradients
from test_gemm_template import SEEDS, _rounded_through

from dew.nn.kernels import gemm, gemm_route, generation, grouped_launch, grouped_matmul, tuning, xla_products
from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling
from dew.nn.kernels.templates.hooks import Hook


def swiglu(gate, up):
    """A SwiGLU epilogue on a paired product's two fp32 accumulators, each rounded to bf16 first and the
    activated gate again, as `activations.gated_product` rounds them."""
    gate, up = gate.astype(jnp.bfloat16), up.astype(jnp.bfloat16)
    return (jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up).astype(jnp.float32)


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
@pytest.mark.parametrize("kernel", ["mosaic", "xla"])
@pytest.mark.parametrize("dense", [True, False], ids=["dense", "grouped"])
def test_projections_side_by_side_are_on_par_with_their_gradients(kernel, dense, request):
    """`gemm.gemm` with `beside` (row 6794): depth 200, which no step divides, pads each matrix; the
    rows' gradient chains the three cotangents' products in one accumulator.
    Draws run in map tasks of 4: the grouped template's in one ran past the group target (row 12637)."""
    sizes = (200,) if dense else (70, 0, 130)
    group_sizes = None if dense else jnp.asarray(sizes, jnp.int32)
    draw = _side_by_side_draw(dense, 200, sizes)

    def together(rows, matrices):
        first, *beside = (matrix[0] for matrix in matrices) if dense else matrices
        return gemm.gemm(rows, first, group_sizes, beside=tuple(beside), out_dtype=jnp.float32,
                         interpret_on_cpu=True)

    def through(rows, matrices, cotangents):
        with generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel):
            return with_gradients(together)(rows, matrices, cotangents)

    def apart(rows, matrices, cotangents):
        return with_gradients(lambda rows, matrices: _apart(rows, matrices, sizes, dense))(rows, matrices,
                                                                                            cotangents)

    assert_as_exact(jax.jit(through), jax.jit(apart), draw, f"projections side by side {kernel}",
                    seeds=marked_seeds(request))


CHAINED = (256, 128, 128)
"""A query's, a key's and a value's widths: an input gradient's three products, chained end to end."""

FEATURES = 256
"""Their rows' width, the input gradient's: a tile chaining three products holds its replay's tile, a
quarter of its columns and whole column units (`grouped_matmul.MosaicGmm._replays`), at 256 columns."""


def test_matrices_side_by_side_of_part_column_tiles_run_in_one_launch_each_its_own():
    """A hyper-connection read's down projection (256 wide) beside its inject (4 wide, no whole column tile
    of the template's): each matrix padded to its own whole column tiles, one launch runs both side by side,
    each output its own matrix's columns; its input gradient one launch of both products chained, the
    inject's 4-deep one padded to whole steps of its own; small integers keep every product and sum exact,
    its value and its rows' and matrices' gradients the products apart."""
    draw = np.random.default_rng(16994)
    x = jnp.asarray(draw.integers(-2, 3, (128, FEATURES)), jnp.bfloat16)
    down, inject = (jnp.asarray(draw.integers(-2, 3, (FEATURES, width)), jnp.bfloat16) for width in (256, 4))
    cotangents = tuple(jnp.asarray(draw.integers(-2, 3, (128, width)), jnp.bfloat16) for width in (256, 4))

    def together(x, down, inject):
        return gemm.gemm(x, down, beside=(inject,), out_dtype=jnp.bfloat16, interpret_on_cpu=True)

    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as launches):
        outs, pull = jax.vjp(together, x, down, inject)
        dx, ddown, dinject = pull(cotangents)
    for part in ("beside", "chained"):
        assert any(isinstance(observed.arguments.op, grouped_matmul.MosaicGmm)
                   and len(observed.arguments.arguments.get(part) or ()) == 1
                   for observed in launches), (part, launches)
    wide = [np.asarray(each, np.float32) for each in (x, down, inject)]
    dout = [np.asarray(each, np.float32) for each in cotangents]
    for got, want in ((outs[0], wide[0] @ wide[1]), (outs[1], wide[0] @ wide[2]),
                      (dx, dout[0] @ wide[1].T + dout[1] @ wide[2].T),
                      (ddown, wide[0].T @ dout[0]), (dinject, wide[0].T @ dout[1])):
        # Each exact sum rounded once to its output's dtype (a bf16 operand's gradient's).
        np.testing.assert_array_equal(np.asarray(got), np.asarray(jnp.asarray(want).astype(got.dtype)))


def test_a_chained_input_gradient_is_priced_at_the_depths_its_launch_pads():
    """The down and inject projections' input gradient chained (a 256-deep product and a 4-deep one) on an
    H100: priced at the depths its launch walks, each padded to whole steps (`_aligned_extents`), as the
    call padded so is priced; once priced at the depths as bound, 260 where its walk steps over 320."""
    from dew.nn.kernels.gemm import _gemm_call
    from dew.nn.kernels.gemm_route import DENSE_SIZES

    bf16 = jnp.bfloat16
    d_down, d_inject = jnp.zeros((256, 256), bf16), jnp.zeros((256, 4), bf16)
    down, inject = jnp.zeros((1, 2048, 256), bf16), jnp.zeros((1, 2048, 4), bf16)
    with generation.assumed("sm90"):
        call, product = _gemm_call(d_inject, inject, DENSE_SIZES, None, (), (), None, (), (), (bf16,),
                                   several=False, transpose_rhs=True, interpret=False, precision=None,
                                   dense=True, paired=None, first=None, gather=None, scatter=None,
                                   summed_as=(bf16,), joined=None, chained=((d_down, down),))
        case = grouped_matmul.grouped_case(*call, product=product, whole=True)
        launch, bound = case.call.bound["mosaic"]
        assert isinstance(launch, grouped_matmul.MosaicGmm), launch
        target = case.call.target
        tile = launch.derived(bound, target)
        assert tile is not None
        padded = launch._aligned(bound, target, config=tile)
        assert launch._walk_seconds(bound, tile, target) == launch._walk_seconds(padded, tile, target)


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


def _chained_gradient(interpret: bool = False) -> Callable:
    """The rows' gradient through three projections side by side, its input gradient's products one
    chained call where a launch takes it (`gemm_route._one_launch`, `_chained_taken`)."""
    def chained(x, wq, wk, wv, dq, dk, dv):
        def projected(x):
            return gemm.gemm(x, wq, beside=(wk, wv), out_dtype=x.dtype, interpret_on_cpu=interpret)

        with generation.chosen(grouped_matmul="mosaic"):
            return jax.vjp(projected, x)[1]((dq, dk, dv))[0]

    return chained


def _plain_gradient(x, wq, wk, wv, dq, dk, dv):
    """`_chained_gradient`'s plain program: each projection apart, its cotangent through its matrix, their
    products added in its reverse pass's order (XLA's)."""
    def projected(x):
        return tuple(jnp.dot(x, w, preferred_element_type=jnp.promote_types(x.dtype, jnp.float32))
                     .astype(x.dtype) for w in (wq, wk, wv))

    return jax.vjp(projected, x)[1]((dq, dk, dv))[0]


@contextlib.contextmanager
def _chained_taken() -> Iterator[None]:
    """On leaving, the input gradient's products one chained call (`gemm_route._one_launch`), as recorded
    by `tuning.seen` in a GPU tier's prepare scope or its `truths_ahead.CompiledTruths.ran` replay."""
    with tuning.seen() as launches:
        yield
    # Every input-gradient launch one of the three products with the other two chained to it: a product
    # run apart beside a chain of two passed where its sum cancelled.
    transposed = [observed.arguments for observed in launches
                  if observed.arguments.arguments.get("trans_rhs")]
    assert transposed and all(len(bound.arguments.get("chained") or ()) == 2 for bound in transposed), (
        launches)


CHAINED_CASES = ("projections", "unequal scales", "cancelling")
"""`a_chained_input_gradient_holds_check_1` draws: scales where one product's sum dwarfs another's in
the one accumulator; k cancelling q so the joined sum carries q's partials into k's cancellation."""


def _chained_draw(case: str):
    """`a_chained_input_gradient_holds_check_1`'s draw of `case` (`CHAINED_CASES`): rows, three matrices
    and their cotangents, NumPy's (a GPU tier's prepare computes on no device)."""
    rows, hidden, widths = 256, 256, (256, 256, 128)

    def draw(seed):
        rng = np.random.default_rng([seed, CHAINED_CASES.index(case)])
        x = rng.normal(size=(rows, hidden))
        matrices = [rng.normal(size=(hidden, width)) / np.sqrt(hidden) for width in widths]
        cotangents = [rng.normal(size=(rows, width)) for width in widths]
        if case == "unequal scales":
            cotangents = [each * scale for each, scale in zip(cotangents, (1.0, 2.0 ** 10, 2.0 ** -10),
                                                               strict=True)]
        if case == "cancelling":
            matrices[1] = -matrices[0]
            cotangents[1] = cotangents[0] + 2.0 ** -6 * cotangents[1]
        return tuple(each.astype(jnp.bfloat16) for each in (x, *matrices, *cotangents))

    return draw


def a_chained_input_gradient_holds_check_1(case: str, interpret: bool = False) -> None:
    """`gemm_route._one_launch`: `gemm.gemm`'s `beside` input gradient as one launch over joined depths,
    holding `chained.guarded_walk`'s GEMM contract; the plain program adds products in XLA's order."""
    with _chained_taken():
        assert_as_exact(jax.jit(_chained_gradient(interpret)), jax.jit(_plain_gradient), _chained_draw(case),
                        f"a chained input gradient: {case}", seeds=SEEDS, truth_fn=_plain_gradient)


def a_chained_input_gradient_is_as_finite_as_its_products_sum(interpret: bool = False) -> None:
    """`mosaic_gpu.guarded_walk` flags the tile and re-walks it with sums bounded: one joined running sum
    past float32's largest, each product's within it (`_chained_overflow`), gave infinities (row 8282)."""
    rows, matrices, cotangents = _chained_overflow()
    operands = (rows, *matrices, *cotangents)
    arm = ahead_arm(jax.jit(_chained_gradient(interpret)), "a chained input gradient's overflow")
    with _chained_taken():
        got = arm(*operands)
    plain = ahead_arm(jax.jit(_plain_gradient), "a chained input gradient's overflow, apart")(*operands)
    expected = np.zeros((128, FEATURES), np.float32)
    expected[:, 0] = 2.0 ** 127
    np.testing.assert_array_equal(np.asarray(plain, np.float32), expected)
    np.testing.assert_array_equal(np.asarray(got, np.float32), expected)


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


@runs("sm90")
@pytest.mark.parametrize("width", [256, 200], ids=["whole column tiles", "padded columns"])
def test_a_pairs_kernel_gradients_take_one_launch_where_their_cotangents_sit_side_by_side(width):
    """`gemm`'s `_gradients_together`, the rows read once, at whole column tiles and at 200 columns alike,
    each cotangent padded to its own whole tiles in the one launch (`grouped_mosaic._beside_widths`); small
    integers exact."""
    draw = np.random.default_rng(1958)
    x = jnp.asarray(draw.integers(-2, 3, (256, 128)), jnp.bfloat16)
    gate, up = (jnp.asarray(draw.integers(-2, 3, (128, width)), jnp.bfloat16) for _ in range(2))
    cotangents = tuple(jnp.asarray(draw.integers(-2, 3, (256, width)), jnp.bfloat16) for _ in range(2))

    def pair(x, gate, up):
        return gemm.gemm(x, gate, None, paired=up, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16,) * 2,
                         interpret_on_cpu=True)

    def gradients(kernel):
        with generation.chosen(grouped_matmul=kernel):
            _, pull = jax.vjp(pair, x, gate, up)
            return pull(cotangents)[1:]

    with generation.assumed("sm90"), tuning.seen() as launches:
        got = gradients("mosaic")
    # Every branch traces (`xla_products.dispatched`), so the products apart trace beside the launch taken.
    besides = {len(seen.arguments.arguments.get("beside") or ()) for seen in launches
               if isinstance(seen.op, grouped_matmul.MosaicTgmm)}
    assert 1 in besides, besides
    with generation.assumed("sm90"):
        want = gradients("xla")
    for found, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(expected, np.float32))


def _gathered_pair_gradients(tokens, table, sizes, gate, up, cotangents, **options):
    """A mixture's gate and up kernel gradients over its tokens where they lie (`gemm.gemm`'s `gather` and
    `paired`): the pair's pullback's matrices' cotangents."""
    def pair(tokens, gate, up):
        return gemm.gemm(tokens, gate, sizes, paired=up, gather=table, out_dtype=tokens.dtype,
                         out_dtypes=(tokens.dtype,) * 2, **options)

    _, pull = jax.vjp(pair, tokens, gate, up)
    return pull(cotangents)[1:]


def _gathered_together(launches) -> list:
    """The kernel gradient launches `launches` saw reading their rows at a table with cotangents beside."""
    return [seen for seen in launches if isinstance(seen.op, grouped_matmul.MosaicTgmm)
            and seen.arguments.arguments.get("beside") and seen.arguments.arguments.get("gather")]


@runs("sm90")
def test_a_gathered_pairs_kernel_gradients_take_one_launch_reading_its_rows_where_they_lie():
    """`gemm`'s `_gradients_together` of a pair whose rows are its tokens at a table (a mixture's gate and up,
    `gather`): one kernel gradient launch, its cotangents side by side and its rows read at the table once
    for both, where each took a launch of its own reading them (row 17768); small integers exact."""
    draw = np.random.default_rng(1962)
    tokens = jnp.asarray(draw.integers(-2, 3, (128, 128)), jnp.bfloat16)
    table = jnp.asarray(draw.permutation(np.repeat(np.arange(128), 2)), jnp.int32)
    sizes = jnp.asarray([96, 160], jnp.int32)
    gate, up = (jnp.asarray(draw.integers(-2, 3, (2, 128, 128)), jnp.bfloat16) for _ in range(2))
    cotangents = tuple(jnp.asarray(draw.integers(-2, 3, (256, 128)), jnp.bfloat16) for _ in range(2))

    def gradients(kernel):
        with generation.chosen(grouped_matmul=kernel):
            return _gathered_pair_gradients(tokens, table, sizes, gate, up, cotangents, interpret_on_cpu=True)

    with generation.assumed("sm90"), tuning.seen() as launches:
        got = gradients("mosaic")
    assert _gathered_together(launches), [type(seen.op).__name__ for seen in launches]
    with generation.assumed("sm90"):
        want = gradients("xla")
    for found, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(expected, np.float32))


def test_a_b300s_mixtures_gate_and_up_kernel_gradients_read_their_gathered_rows_once():
    """A B300's mixture of 32768 tokens of 2048, routed eight ways to 262144 rows over 256 experts, its gate
    and up 512 wide each (`gemm.gemm`'s `gather` and `paired`), traced as a step lowers it: its kernel
    gradients one launch at the tile it derives, its rows read at their table once for both, where each
    read them in a launch of its own (row 17768)."""
    bf16 = jnp.bfloat16
    matrix = jax.ShapeDtypeStruct((256, 2048, 512), bf16)
    cotangent = jax.ShapeDtypeStruct((262144, 512), bf16)
    shapes = (jax.ShapeDtypeStruct((32768, 2048), bf16), jax.ShapeDtypeStruct((262144,), jnp.int32),
              jax.ShapeDtypeStruct((256,), jnp.int32), matrix, matrix, (cotangent, cotangent))
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.eval_shape(_gathered_pair_gradients, *shapes)
    together = _gathered_together(launches)
    assert together and all(seen.config is not None for seen in together), together


def _round_trip(gradient):
    """A widened bank's gradient as its read's reverse hands it on: rounded to its bf16 leaf and widened again
    for the exchange rounds' sum (`moe._read_wide`'s, row 17770)."""
    return gradient.astype(jnp.bfloat16).astype(jnp.float32)


def _blocks_round_trip(gradient):
    """`_round_trip` read 32 columns at a time: a hook reading whole blocks, every tile it is called at
    whole blocks of 32 columns."""
    return _round_trip(gradient.reshape(*gradient.shape[:-1], -1, 32)).reshape(gradient.shape)


@runs("sm90")
@pytest.mark.parametrize("gathered", [False, True], ids=["rows as they lie", "rows at a table"])
def test_a_pairs_kernel_gradients_store_through_one_hook_in_their_one_launch(gathered):
    """`gemm_route.kernel_gradients_beside` through an epilogue (`_matrix_hooked`'s: every matrix's
    cotangent's consumers alike, a widened bank's round trip through bf16, row 17770): one launch, its
    cotangents side by side, each gradient stored through the epilogue as the sums apart are, its rows as
    they lie and at a table alike; small integers exact, each sum rounded to bf16 as written."""
    from dew.nn.kernels.templates.gemm.hooks import MatrixCotangent

    draw = np.random.default_rng(1963)
    tokens = jnp.asarray(draw.integers(-2, 3, (128 if gathered else 256, 128)), jnp.bfloat16)
    table = jnp.asarray(draw.permutation(np.repeat(np.arange(128), 2)), jnp.int32) if gathered else None
    sizes = (96, 160)
    cotangents = tuple(jnp.asarray(draw.integers(-2, 3, (256, 128)), jnp.bfloat16) for _ in range(2))
    with generation.assumed("sm90"), tuning.seen() as launches:
        got = gemm_route.kernel_gradients_beside(
            tokens, cotangents, jnp.asarray(sizes, jnp.int32), table, out_dtype=jnp.float32, precision=None,
            interpret_on_cpu=True, epilogue=MatrixCotangent(_round_trip, "float32"))
    hooked = [seen for seen in launches if isinstance(seen.op, grouped_matmul.MosaicTgmm)
              and seen.arguments.arguments.get("beside") and seen.arguments.arguments["hooks"].epilogue]
    assert hooked, [type(seen.op).__name__ for seen in launches]
    rows = np.asarray(tokens, np.float64)[np.asarray(table) if gathered else slice(None)]
    bounds = np.cumsum((0, *sizes))
    for found, cotangent in zip(got, cotangents, strict=True):
        wide = np.asarray(cotangent, np.float64)
        sums = np.stack([rows[start:end].T @ wide[start:end] for start, end in itertools.pairwise(bounds)])
        want = _round_trip(jnp.asarray(sums, jnp.float32))
        np.testing.assert_array_equal(np.asarray(found), np.asarray(want))


def _wide_doubled(gradient):
    """A gradient doubled where 128 columns wide, as it is else: a hook whose program reads its domain."""
    return gradient * 2 if gradient.shape[-1] == 128 else gradient


_WIDTH_SCALES = {width: jnp.asarray(1 / width, jnp.float32) for width in (128, 64)}
"""A scale a gradient's width, each an array its hook captures (`_width_scaled`); one at any other width
(a block a launch's price traces its hook at)."""


def _width_scaled(gradient):
    """A gradient scaled by its width's captured scale: a hook whose program's constant reads its domain, its
    equations alike at every width."""
    return gradient * _WIDTH_SCALES.get(gradient.shape[-1], jnp.ones((), jnp.float32))


def _nested_width_scaled(gradient):
    """`_width_scaled` within a nested program (`jax.jit`), its constant captured there."""
    return jax.jit(_width_scaled)(gradient)


def _selected_beside(found) -> list[str]:
    """The launches a selected GPU arm chose (`grouped_matmul.weighed`'s calls, those `case_launch` ran) for
    the calls holding cotangents side by side (`beside`), none of the traced portable arm's calls apart."""
    name = grouped_matmul.MosaicTgmm.name
    return [kernel for call, kernel in found
            if name in call.bound and call.bound[name][1].arguments.get("beside")]


def _hooked_beside(tokens, cotangents: tuple, hook: Callable, *, declared: bool = False):
    """`gemm_route.kernel_gradients_beside` of `tokens` with `cotangents` over two groups (96 and 160 rows),
    each gradient stored through `hook` (`MatrixCotangent`; `declared` column-local, `ColumnLocal`),
    interpreted."""
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal, MatrixCotangent

    epilogue = MatrixCotangent(hook, "float32")
    return gemm_route.kernel_gradients_beside(
        tokens, cotangents, jnp.asarray((96, 160), jnp.int32), None, out_dtype=jnp.float32, precision=None,
        interpret_on_cpu=True, epilogue=ColumnLocal(epilogue, rows_local=True) if declared else epilogue)


def _grouped_sums(tokens, cotangent) -> jax.Array:
    """`_hooked_beside`'s groups' kernel gradient of `cotangent`, exactly, in fp32."""
    rows, wide = np.asarray(tokens, np.float64), np.asarray(cotangent, np.float64)
    return jnp.asarray(np.stack([rows[start:end].T @ wide[start:end]
                                 for start, end in itertools.pairwise((0, 96, 256))]), jnp.float32)


@runs("sm90")
def test_a_pairs_kernel_gradients_of_unequal_widths_store_through_one_hook_binding_each_width():
    """`gemm_route.kernel_gradients_beside` of a query's and a key's cotangents (128 and 64 columns, a
    grouped-query projection's) through one epilogue (row 17770): bound at each gradient's own width
    (`locality.bound`), one launch runs a hook declared local (`ColumnLocal`, bound as it is at every
    width) and a plain one each width's binding of which is one cell's program, every value it captures the
    same (`locality._alike`: the round trip through bf16, row 17883, each gradient exactly the hook of its
    sums; a scale its trace holds, admitted as traced); a hook reading its width binds another program at
    each, which no launch shares, so it refuses (`KernelRefused`), never the first width's program run on the
    other's gradient: by a branch, by a constant it captures (in a nested program too), or by which of its
    trace's scalars it takes, alike in shape and dtype."""
    from dew.nn.kernels import selection

    draw = np.random.default_rng(1964)
    tokens = jnp.asarray(draw.integers(-2, 3, (256, 128)), jnp.bfloat16)
    cotangents = tuple(jnp.asarray(draw.integers(-2, 3, (256, width)), jnp.bfloat16) for width in (128, 64))
    for declared in (True, False):
        with generation.assumed("sm90"), grouped_matmul.weighed() as selected:
            got = _hooked_beside(tokens, cotangents, _round_trip, declared=declared)
        # One grouped launch over both cotangents, never the hook run on each gradient apart.
        assert _selected_beside(selected) == [grouped_matmul.MosaicTgmm.name], selected
        for found, cotangent in zip(got, cotangents, strict=True):
            want = _round_trip(_grouped_sums(tokens, cotangent))
            np.testing.assert_array_equal(np.asarray(found), np.asarray(want))
    for reading in (_wide_doubled, _width_scaled, _nested_width_scaled):
        with generation.assumed("sm90"), pytest.raises(selection.KernelRefused):
            _hooked_beside(tokens, cotangents, reading)

    def scaled(query_scale, key_scale, *, by_width: bool):
        def hook(gradient):
            return gradient * (key_scale if by_width and gradient.shape[-1] == 64 else query_scale)

        return _hooked_beside(tokens, cotangents, hook)

    # Traced alone (`jax.eval_shape`): its scalars are its trace's values, which the launch's admission reads.
    scales = (jnp.float32(0.5), jnp.float32(0.25))
    with generation.assumed("sm90"):
        jax.eval_shape(functools.partial(scaled, by_width=False), *scales)
        with pytest.raises(selection.KernelRefused):
            jax.eval_shape(functools.partial(scaled, by_width=True), *scales)


@runs("sm90")
def test_a_hooked_pairs_side_by_side_launch_is_priced_where_its_program_emits_it():
    """`gemm_route.kernel_gradients_beside` through an epilogue (row 17770): its admission decides the launch
    unreported (`grouped_matmul.takes_launch`, on the call bound once for it, `grouped_case`), so the
    side-by-side launch a weighing block prices (`grouped_matmul.weighed`) is the one its program emits
    (`tuning.seen`), alike in its cotangents beside, once, never a second its admission alone made."""
    draw = np.random.default_rng(1966)
    tokens = jnp.asarray(draw.integers(-2, 3, (256, 128)), jnp.bfloat16)
    cotangents = tuple(jnp.asarray(draw.integers(-2, 3, (256, 128)), jnp.bfloat16) for _ in range(2))
    with generation.assumed("sm90"), grouped_matmul.weighed() as bound, tuning.seen() as launches:
        _hooked_beside(tokens, cotangents, _round_trip)
    tgmm = grouped_matmul.MosaicTgmm.name

    def beside(arguments) -> tuple:
        return tuple((each.shape, each.dtype) for each in arguments.get("beside") or ())

    priced = [beside(call.bound[tgmm][1].arguments) for call, kernel in bound
              if kernel == tgmm and call.bound[tgmm][1].arguments.get("beside")]
    emitted = [beside(each.arguments.arguments) for each in launches
               if isinstance(each.op, grouped_matmul.MosaicTgmm) and each.arguments.arguments.get("beside")]
    assert len(priced) == 1 and priced == emitted, (priced, emitted)


@runs("sm90")
def test_a_vmapped_pairs_hooked_kernel_gradients_run_each_items_one_launch():
    """`gemm_route.kernel_gradients_beside` through an epilogue, vmapped over two items (row 17770): each
    item its own one launch over its cotangents side by side, as the call admitted it, never the hook run on
    each gradient apart; each gradient exactly the hook of its item's sums."""
    draw = np.random.default_rng(1965)
    tokens = jnp.asarray(draw.integers(-2, 3, (2, 256, 128)), jnp.bfloat16)
    cotangents = tuple(jnp.asarray(draw.integers(-2, 3, (2, 256, 128)), jnp.bfloat16) for _ in range(2))
    with generation.assumed("sm90"), grouped_matmul.weighed() as selected:
        got = jax.vmap(lambda tokens, *cotangents: _hooked_beside(tokens, cotangents, _round_trip))(
            tokens, *cotangents)
    # Each item's one grouped launch (its loop's body traced once), never the hook run on each apart.
    assert _selected_beside(selected) == [grouped_matmul.MosaicTgmm.name], selected
    for found, cotangent in zip(got, cotangents, strict=True):
        for item in range(2):
            want = _round_trip(_grouped_sums(tokens[item], cotangent[item]))
            np.testing.assert_array_equal(np.asarray(found[item]), np.asarray(want))


def _hooked_pullback(product, operands: tuple, cotangents: tuple):
    """`product`'s launch's hooked pullback as the algebra's pass calls it (`hooked._call`): its span's glue
    (`KernelGlue`, its `hooked` called through its `layout`) and the span's operands, typed."""
    from reference_error import equations

    from dew.nn.derivative_kinds import KernelGlue, marked_call_p

    closed = jax.make_jaxpr(lambda *values: jax.vjp(product, *values)[1](cotangents))(*operands)
    spans = [each for each in equations(closed.jaxpr) if each.primitive is marked_call_p
             and isinstance(each.params["kind"], KernelGlue) and each.params["kind"].hooked is not None]
    assert spans, closed
    return spans[0].params["kind"], [jax.ShapeDtypeStruct(var.aval.shape, var.aval.dtype)
                                     for var in spans[0].invars]


def test_a_pairs_matrices_hooked_together_fuse_into_their_one_launch_and_never_one_alone():
    """`gemm.gemm`'s pullback hooked at both matrices of a gated pair (`Realization.hooked_operands`, the
    pair's leaf beside the matrix's: a widened bank's gate and up rounded through bf16, row 17770) on an
    assumed H100: one kernel gradient launch, its cotangents side by side, each gradient stored through the
    hook, one result each in the operands' order; hooked at one of them alone it refuses (`KernelRefused`),
    the pair never split from its one launch, its consumers left as written."""
    from dew.nn.kernels import selection

    bf16 = jnp.bfloat16
    sizes = jnp.asarray([96, 160], jnp.int32)

    def pair(tokens, gate, up):
        return gemm.gemm(tokens, gate, sizes, paired=up, out_dtype=bf16, out_dtypes=(bf16,) * 2)

    shapes = (jax.ShapeDtypeStruct((256, 128), bf16), *(jax.ShapeDtypeStruct((2, 128, 128), bf16),) * 2)
    glue, typed = _hooked_pullback(pair, shapes, (jax.ShapeDtypeStruct((256, 128), bf16),) * 2)

    def hooked(operand):
        call = functools.partial(glue.hooked, hook=Hook(_round_trip), stored_as=("float32",),
                                 operand=operand)
        return jax.eval_shape(functools.partial(glue.layout, call), *typed)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        fused, rest = hooked((1, 3))
    assert [(each.shape, each.dtype) for each in fused] == [((2, 128, 128), jnp.float32)] * 2, fused
    assert [each.shape for each in rest] == [(256, 128)], rest
    together = [seen for seen in launches if isinstance(seen.op, grouped_matmul.MosaicTgmm)
                and seen.arguments.arguments.get("beside") and seen.arguments.arguments["hooks"].epilogue]
    assert together, [type(seen.op).__name__ for seen in launches]
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        for alone in (1, 3):
            with pytest.raises(selection.KernelRefused):
                hooked(alone)


def test_a_query_and_keys_matrices_hooked_together_fuse_where_their_update_is_declared_local():
    """`gemm.gemm`'s pullback of a query's and a key's matrices side by side (`beside`, 128 and 64 columns,
    a grouped-query projection's) hooked at both (row 17770) on an assumed H100: an update its maker
    declares local (`ColumnLocal`, kept through the kernel gradients' `MatrixCotangent`, at any slice or at
    blocks of 32 columns, its unit kept too: row 17897), and a plain one
    whose binding at each width is one cell's program (`locality._alike`, row 17883), one kernel gradient
    launch over their cotangents side by side, one result each in the operands' order; one reading its
    gradient's width binds each width's own program, which no launch shares, so it refuses
    (`KernelRefused`), its consumers left as written."""
    from dew.nn.kernels import selection
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    bf16 = jnp.bfloat16
    sizes = jnp.asarray([96, 160], jnp.int32)

    def projections(tokens, query, keys):
        return gemm.gemm(tokens, query, sizes, beside=(keys,), out_dtype=bf16)

    shapes = (jax.ShapeDtypeStruct((256, 128), bf16), jax.ShapeDtypeStruct((2, 128, 128), bf16),
              jax.ShapeDtypeStruct((2, 128, 64), bf16))
    cotangents = (jax.ShapeDtypeStruct((256, 128), bf16), jax.ShapeDtypeStruct((256, 64), bf16))
    glue, typed = _hooked_pullback(projections, shapes, cotangents)
    matrices = tuple(place for place in glue.hooked_operands if len(typed[place].shape) == 3)
    assert len(matrices) == 2, glue.hooked_operands

    def hooked(update):
        call = functools.partial(glue.hooked, hook=Hook(update), stored_as=("float32",), operand=matrices)
        return jax.eval_shape(functools.partial(glue.layout, call), *typed)

    for update in (ColumnLocal(_round_trip, rows_local=True), _round_trip,
                   ColumnLocal(_blocks_round_trip, rows_local=True, unit=32)):
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
              tuning.seen() as launches):
            fused, _ = hooked(update)
        assert [each.shape for each in fused] == [(2, 128, 128), (2, 128, 64)], (update, fused)
        together = [seen for seen in launches if isinstance(seen.op, grouped_matmul.MosaicTgmm)
                    and seen.arguments.arguments.get("beside") and seen.arguments.arguments["hooks"].epilogue]
        assert together, (update, [type(seen.op).__name__ for seen in launches])
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        for update in (_wide_doubled, _width_scaled):
            with pytest.raises(selection.KernelRefused):
                hooked(update)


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


@pytest.mark.parametrize("generation_name", ["sm90", "sm100"])
def test_matrices_side_by_side_derive_the_tile_of_one_matrix_of_their_columns(generation_name):
    """A dense product of two matrices side by side (`gemm.gemm`'s `beside`: a 4B's and a 9B's gate and up
    over 12288 rows) derives the tile a plain product of one matrix of their columns does, its walk ranking
    its tiles as that product's (`_walks_alone`), where an H100's 4B gate and up derived 128 x 256 side by
    side and 128 x 192 as one matrix."""
    def tile(product, *shapes):
        with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
              tuning.seen() as seen):
            jax.eval_shape(product, *shapes)
        [config] = {each.config for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)}
        return config

    bf16 = jnp.bfloat16
    for depth, width in ((2560, 9216), (4096, 12288)):
        rows = jax.ShapeDtypeStruct((12288, depth), bf16)
        half = jax.ShapeDtypeStruct((depth, width), bf16)
        whole = jax.ShapeDtypeStruct((depth, 2 * width), bf16)
        beside = tile(lambda x, gate, up: gemm.gemm(x, gate, beside=(up,), out_dtype=bf16), rows, half, half)
        plain = tile(lambda x, matrix: gemm.gemm(x, matrix, out_dtype=bf16), rows, whole)
        assert beside == plain, (depth, width, beside, plain)
