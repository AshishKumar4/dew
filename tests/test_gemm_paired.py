"""The template's paired product (`gemm.gemm`'s `paired`: two matrices of one shape multiplied by the same
rows, one launch, its epilogue reading both fp32 accumulators): its check 1 against the two products
combined, through every mode of its epilogue, at a named compute dtype and without an epilogue, and its
lowering; the hooked cases it shares are test_gemm_template's."""

import contextlib
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import generations, runs
from map_judge import marked_seeds
from reference_error import ahead_arm, assert_as_exact, with_gradients
from test_gemm_template import SEEDS, _rounded_through

from dew.nn.kernels import gemm, generation, grouped_launch, grouped_matmul, tuning, xla_products
from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling
from dew.nn.kernels.templates.hooks import Hook


def swiglu(gate, up):
    """A SwiGLU epilogue on a paired product's two fp32 accumulators, each rounded to bf16 first and the
    activated gate again, as `activations.gated_product` rounds them."""
    gate, up = gate.astype(jnp.bfloat16), up.astype(jnp.bfloat16)
    return (jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up).astype(jnp.float32)


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_a_paired_products_epilogue_reads_its_fp32_accumulators_in_every_mode(generation_name):
    """A paired product's epilogue (a product of its two accumulators, fp32 out) at a named compute dtype,
    whole on warpgroup MMA or apart on mma.sync: its value, every reverse gradient and its forward-mode
    tangent read the two fp32 accumulators, as the composed program's (two portable projections summed
    wide, their product), so its derivatives are of one function: each on par with that program's from
    float64 truth (check 1)."""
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
    """`gemm.gemm` of bf16 rows by a query's, a key's and a value's matrices side by side (`beside`; widths
    512, 128, 128 at a depth of 200, which no step divides, each matrix's padded) on an H100, interpreted,
    its launch Mosaic GPU's one side-by-side launch or XLA's products, fp32 outputs: the outputs, the rows'
    gradient (the three cotangents' products chained in one accumulator) and each matrix's on par with
    XLA's products apart against float64, a dense call's and a grouped call's (row 6794). Its draws run in map
    tasks of 4: the grouped template's took 130 s in one, past the group target (row 12637)."""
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


def _chained_overflow(dtype=jnp.bfloat16) -> tuple:
    """Rows of zeros and matrices of `CHAINED` widths by `FEATURES`, cotangents of 2^63 at a product's
    first columns: the value's products (the transpose order's first) +2^126 at feature 0's two first
    columns, 2^127 in all; the key's +2^126 there and -2^126 two columns into its second 64-step, 0 in
    all; the query's none. Each product's own sums and the total (2^127) lie in float32's range; one running
    sum over the joined contraction meets 2^128 at the key's first step (base review 0711d5f57 F2). Host
    arrays, NumPy's, in `dtype`: a GPU tier's prepare computes on no device."""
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
    """The rows' gradient through three projections side by side (`gemm.gemm`'s `beside`), the template
    named: a function of the rows, the query's, key's and value's matrices and their cotangents, its input
    gradient's products one chained call where a launch takes it (`gemm_route._one_launch`, `_chained_taken`),
    interpreted where `interpret` asks on a CPU."""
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
    """Within the block, the launches its gradient arms bind recorded (`tuning.seen`: where a GPU tier's
    prepare traces them in its target's scope, and where its run replays the records of the programs it
    prepared, `truths_ahead.CompiledTruths.ran`), their input gradient's products one chained call
    (`gemm_route._one_launch`), not the products apart, on leaving it (base review d0bc7dee6 F2; 68e1f210f
    F1: a trace before the prepare's scope saw no GPU generation)."""
    from dew.nn.kernels import tuning

    with tuning.seen() as launches:
        yield
    # Every input-gradient launch one of the three products with the other two chained to it: a product
    # run apart beside a chain of two passed where its sum cancelled (base review 5028c8148 F1).
    transposed = [observed.arguments for observed in launches
                  if observed.arguments.arguments.get("trans_rhs")]
    assert transposed and all(len(bound.arguments.get("chained") or ()) == 2 for bound in transposed), (
        launches)


CHAINED_CASES = ("projections", "unequal scales", "cancelling")
"""The chained input gradient's check 1 draws (`a_chained_input_gradient_holds_check_1`): q, k and v's
cotangents at one scale; at scales 2^10 apart, so one product's sum dwarfs another's in the one accumulator;
and k's product cancelling q's across their boundary (k's matrix q's negated, its cotangent q's plus 2^-6 of
noise), so the joined sum carries q's partials into k's cancellation (base review c3b97e20f F1, F7)."""


def _chained_draw(case: str):
    """`a_chained_input_gradient_holds_check_1`'s draw of `case` (`CHAINED_CASES`): the rows, three matrices
    (hidden 256, widths 256, 256 and 128) and their cotangents, bf16, NumPy's (a GPU tier's prepare computes
    on no device)."""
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
    """Three projections side by side (`gemm.gemm`'s `beside`), their input gradient one launch over their
    joined depths (`gemm_route._one_launch`, the template named), on par from float64 with the plain program's
    (each projection apart, its cotangent through its matrix, their products added in its reverse pass's
    order: XLA's), over `CHAINED_CASES`' draws (check 1; base review c3b97e20f F7): on this GPU (the GEMM
    flows' Hopper and Blackwell cells), or interpreted (`interpret`). The chained launch's contract is a
    GEMM's over the joined depth (`chained.guarded_walk`), held here."""
    with _chained_taken():
        assert_as_exact(jax.jit(_chained_gradient(interpret)), jax.jit(_plain_gradient), _chained_draw(case),
                        f"a chained input gradient: {case}", seeds=SEEDS, truth_fn=_plain_gradient)


def a_chained_input_gradient_is_as_finite_as_its_products_sum(interpret: bool = False) -> None:
    """Three projections side by side, their input gradient one launch over their joined depths
    (`_chained_gradient`, `_chained_taken`): where one running sum over the joined contraction passes
    float32's largest while each product's own sum and the total lie within it (`_chained_overflow`), the
    launch flags the tile and walks it again with its sums bounded (`mosaic_gpu.guarded_walk`): the gradient
    is the plain program's, 2^127 at feature 0 and zero elsewhere, where one running sum gave infinities
    (row 8282). On this GPU (the GEMM flows' Hopper and Blackwell cells, base review d0bc7dee6 F2), each
    arm compiled ahead (`ahead_arm`), or interpreted (`interpret`)."""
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


WALKED = tiling.Tiles(128, 256, 64, 2, 1, warpgroups=2, family="wgmma")
"""The chained launch's tile the protocol checker walks: 128 x 256 x 64 over a two-stage ring."""


def test_a_ping_pong_chained_launch_flags_its_tiles():
    """The overflow witness's three products through one chained launch on a Hopper's ping-pong tile
    (`Tiles.pingpong`: each consumer a whole tile in turn), interpreted: its one finishing consumer writes its
    tile's one flag (`Tiles.sharing`), the flagged tile walked again, the plain program's 2^127 at feature 0
    (base review c3b97e20f F5: flags written by consumer left a tile's other slot unwritten)."""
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
    """`products`' `(cotangent, matrix)` pairs (NumPy's, a matrix `[groups, features, width]`, or abstract:
    `jax.ShapeDtypeStruct`s, given as they are) as one chained launch (`mosaic_gpu.gmm`'s `chained`, the
    first the call's own) over `multiprocessors`, interpreted as `interpret` says, at `tiles` (the template's
    128 x 256 tile where None: three products' replay a quarter of it, whole column units,
    `chained.replay_tile`), its groups' rows `sizes` (None: dense), in `dtype`: the launch, a function of its
    operands, and those operands, each pair's in turn; the one fixture of a chained launch its checks vary
    (base review 3150e8dfc F3)."""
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
    """A grouped chained launch whose first group's tile overflows its one running sum (`_chained_overflow`'s
    products on the first 64 rows, zeros elsewhere) where another tile of the same rows stays finite (a
    second group's at the same row tile, or the table's unused entry finishing zeros): each tile's flag is its
    table entry's own (`chained.flag_row`), so the overflowing tile is walked again and gives the plain sum,
    2^127 at feature 0; one flag a row tile let the finite tile's clear it (237e8e558 F1)."""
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


def test_a_tiles_flag_reads_only_the_rows_it_stores():
    """A grouped fp16 chained launch of three products, its groups [1, 127] in one row tile: the first
    product's cotangent 2^15 at a column on group 1's rows, group 0's matrix 2^15 there, so group 0's table
    entry multiplies rows it never stores into fp16's infinity, while every row it stores, and group 1's, is
    finite (group 1's matrix one there). The launch's per-tile flags (its int32 output) are all clear, no tile
    walked again, and its gradient is the plain program's; flagging the discarded rows set group 0's (base
    review d0bc7dee6 F3)."""
    from kernel_outputs import launched_outputs

    products = [(np.zeros((128, width), np.float32), np.zeros((2, FEATURES, width), np.float32))
                for width in CHAINED]
    products[0][0][1:, 0] = 2.0 ** 15
    products[0][1][0, 0, 0], products[0][1][1, 0, 0] = 2.0 ** 15, 1.0
    sizes = (1, 127)
    launch, operands = _chained_call(products, sizes, jnp.float16)
    with generation.assumed("sm90"):
        found = launched_outputs(launch, *operands)
    flags = [output for name, outputs in found if tiling.GUARDED_GMM not in name for output in outputs
             if output.dtype == np.int32]
    assert flags and not any(np.asarray(each).any() for each in flags), flags
    expected = _plain_sum(products, sizes, jnp.float16)
    assert expected[1, 0] == 2.0 ** 15 and np.isfinite(expected).all()
    np.testing.assert_array_equal(_chained_launch(products, sizes, jnp.float16), expected)


def test_a_flagged_tiles_walk_keeps_its_operands_least_values():
    """A dense fp16 chained launch of three products whose tile is flagged by an infinite cotangent entry
    (row 0's), another row of it the least fp16 value (2^-24) times 2^15: the bounded walk sums each product
    over its own depth on its operands as given, so that row's gradient is 2^-9, as the plain program's; rows
    scaled down in their own dtype lost it to zero (237e8e558 F2)."""
    widths = (256, 128, 128)
    products = [(np.zeros((128, width), np.float32), np.zeros((1, FEATURES, width), np.float32))
                for width in widths]
    products[0][1][0, 0, 0] = 2.0 ** 15
    products[0][0][1, 0] = 2.0 ** -24
    products[0][0][0, 0] = np.inf
    got = _chained_launch(products, None, jnp.float16)
    expected = _plain_sum(products, None, jnp.float16)
    assert expected[1, 0] == 2.0 ** -9 and not np.isfinite(expected[0]).all()
    np.testing.assert_array_equal(got, expected)


def test_a_chained_sum_overflowing_its_output_dtype_is_walked_again():
    """A dense fp16 chained launch whose products' own sums are 65504, then 2^30 and -2^30 in two steps (0),
    then 0: the plain program's total, 65504, is fp16's largest, where the joined fp32 sum ends at a finite
    65536 (2^30 + 65504 rounds to 2^30 + 65536), an fp16 infinity once stored. The launch flags its tile by
    the value it stores, not its fp32 sum, so the bounded walk gives the plain program's 65504 (base review
    b1ab251ac F1)."""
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
    """A chained launch's bounded walk walks the tiles its flagged walk flags alone (`chained.guarded_walk`),
    a running sum gone non-finite, which is rare: its launch states its common walk, no tile walked, so no
    FLOP and only its flags' and groups' table's bytes, where the flagged launch states its products. Row
    15428: a 20 us replay stated a chained product's 3.09 TFLOP, which XLA's scheduler read. The tiles its
    data flags are no count, so Dew's FLOP count leaves the replay's work unsized, never exact at zero
    (`instrumentation.UNSIZED`), the flagged launch's counted."""
    from jax.core import ShapedArray

    from dew.nn import programs
    from dew.nn.kernels.templates.cost import stored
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
def test_a_pairs_kernel_gradients_run_as_one_launch_over_their_cotangents_side_by_side():
    """A paired product's two kernel gradients through `gemm`'s reverse mode (`_gradients_together`) on an
    H100, interpreted where the process interprets: one kernel gradient launch over both cotangents side by
    side (`tuning.seen`: a Mosaic kernel gradient whose `beside` holds the second's), the rows read once, each
    gradient its matrix's, bitwise XLA's over small integers (every product and sum exact)."""
    draw = np.random.default_rng(1958)
    x = jnp.asarray(draw.integers(-2, 3, (256, 128)), jnp.bfloat16)
    gate, up = (jnp.asarray(draw.integers(-2, 3, (128, 256)), jnp.bfloat16) for _ in range(2))
    cotangents = tuple(jnp.asarray(draw.integers(-2, 3, (256, 256)), jnp.bfloat16) for _ in range(2))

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


def test_a_vmapped_grouped_pairs_kernel_gradients_take_each_batches_own_groups():
    """A grouped paired product's reverse mode vmapped over a batch whose group sizes differ batch to batch
    (a pipeline stage's): each batch's kernel gradients, as the products apart compute them for its own
    groups, its sizes an operand of the cotangents side by side (`gemm._gemm_t_beside`), never a constant a
    batching rule lifts."""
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


@runs("sm90")
def test_a_pairs_kernel_gradients_no_launch_takes_side_by_side_run_apart_on_a_named_launch():
    """Mosaic GPU's launch named for a pair whose cotangents are no whole column tiles side by side (200
    columns each, `beside.refusal`), each of which its own launch pads: the reverse mode runs them apart,
    each its own kernel gradient launch, rather than raising the named launch's refusal of the compound
    call (`gemm_route._mosaic_route`'s optional form)."""
    x = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    matrix = jax.ShapeDtypeStruct((128, 200), jnp.bfloat16)

    def gradients(x, gate, up):
        _, pull = jax.vjp(lambda x, gate, up: gemm.gemm(x, gate, None, paired=up, out_dtype=jnp.bfloat16,
                                                       out_dtypes=(jnp.bfloat16,) * 2, interpret_on_cpu=True),
                          x, gate, up)
        return pull((jnp.ones((256, 200), jnp.bfloat16),) * 2)[1:]

    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches):
        shapes = jax.eval_shape(gradients, x, matrix, matrix)
    assert [each.shape for each in shapes] == [(128, 200)] * 2
    kernel_gradients = [seen for seen in launches if isinstance(seen.op, grouped_matmul.MosaicTgmm)]
    assert kernel_gradients and not any(seen.arguments.arguments.get("beside") for seen in kernel_gradients)

