"""Grouped GEMM: Hopper's `dew.nn.kernels.templates.gemm.mosaic_gpu` held to check 2's native GEMM
contract (tests/native_certificates.py); the MoE dispatcher; `dew.nn.kernels.templates.cost`."""


import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from certified import lane
from generation_support import INTERPRETS, on_the_host
from jax.sharding import Mesh
from native_certificates import forward_products, kernel_gradient_products, native_dot_ends
from op_certificates import BFLOAT16, FLOAT16, FLOAT32

from dew.nn.kernels import gemm, generation, grouped_launch
from dew.nn.kernels.templates.gemm import mosaic_gpu, mosaic_tgmm, tiling
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel


SIZES = {"ragged": [0, 70, 1, 100, 0], "one-group": [200], "all-empty": [0, 0, 0], "aligned": [64, 64, 64, 8],
         "unrouted-tail": [3, 0, 120], "tile-boundaries": [100, 0, 128, 129, 3, 40]}


ROWS, DEPTH, WIDTH = 200, 128, 256
"""The rows a draw holds at least (`operands`): its groups' rows where they are more (`tile-boundaries`: 400,
groups that start inside a 128-row tile, end past one, and an empty one between)."""


def rounded(values, dtype) -> np.ndarray:
    """`values` rounded to `dtype` and held in float64, on the host (a GPU tier's prepare computes on no
    device)."""
    return np.asarray(values).astype(dtype).astype(np.float64)


def operands(sizes, dtype, seed=0, tail=0):
    """Rows (`ROWS`, or the groups' and `tail` more where they are more), per-group matrices and a cotangent,
    rounded to `dtype`, and the group of each row (-1 past the routed ones)."""
    rng = np.random.default_rng(seed)
    rows = max(ROWS, sum(sizes) + tail)
    x = rounded(rng.normal(size=(rows, DEPTH)), dtype)
    w = rounded(rng.normal(size=(len(sizes), DEPTH, WIDTH)) / np.sqrt(DEPTH), dtype)
    dy = rounded(rng.normal(size=(rows, WIDTH)), dtype)
    group = np.full(rows, -1)
    group[:sum(sizes)] = np.repeat(np.arange(len(sizes)), sizes)
    return x, w, dy, group


EVERY_GROUPING = [0, 64, 64, 1, 70, 128, 129, 0, 3]
"""`SIZES`' groupings in one: empty groups, two aligned to a 64-row tile, one of a row, groups starting inside
a 128-row tile and ending past one, a short last one, and unrouted rows past them (the cells' tail)."""


@INTERPRETS
@pytest.mark.parametrize(("grouping", "dtype", "turn"), [("every grouping", jnp.bfloat16, 0),
                                                         ("every grouping", jnp.float16, 1),
                                                         ("all-empty", jnp.bfloat16, 1)])
def test_the_hopper_grouped_matmuls_sum_each_groups_rows_as_exactly_as_xla(grouping, dtype, turn):
    """`mosaic_gpu.gmm`, `mosaic_tgmm.tgmm`: summed in fp32, rounded once (check 2's native GEMM contract)
    at shared row blocks; unrouted rows, empty groups zero; `turn` meets each dtype, tile, orientation."""
    sizes = EVERY_GROUPING if grouping == "every grouping" else SIZES[grouping]
    x, w, dy, group = operands(sizes, dtype, tail=21)
    fmt = FORMAT[dtype]
    # Each product set's admitted values once (`ends`), every tile held to them: their exact sums, computed
    # again per tile, were a fifth of the cell's sampled time.
    forward = ends(forward_products(x[:sum(sizes)], w, sizes, fmt), fmt)
    kernel_gradient = [ends(products, FLOAT32) for products in kernel_gradient_products(x, dy, sizes, fmt)]
    arrays = [jnp.asarray(value, dtype) for value in (x, w, dy)]
    group_sizes = jnp.asarray(sizes, jnp.int32)
    # One warpgroup a tile at two row blocks, and two (CUTLASS's cooperative schedule; a pair of
    # multiprocessors the interpreter does not model, the GPU's tile gate runs).
    tiled = [tiling.Tiles(64, 64, 64, 2, 1, family='wgmma'),
             tiling.Tiles(128, 64, 64, 2, 1, family='wgmma'),
             tiling.Tiles(128, 64, 64, 2, 1, warpgroups=2, family='wgmma'),
             tiling.Tiles(128, 256, 64, 2, 1, warpgroups=2, family='wgmma')]
    def gmm(x, w, sizes, *, tiles, transpose):
        # One program a launch, its matrix read as it lies: run op by op, each of the launch's operations
        # was compiled apart.
        return mosaic_gpu.gmm(x, jnp.swapaxes(w, 1, 2) if transpose else w, sizes, tiles=tiles,
                              transpose_rhs=transpose, out_dtype=dtype, multiprocessors=1,
                              interpret=grouped_launch.INTERPRETED)

    for index, tiles in enumerate(tiled):
        transpose = bool((index + turn) % 2)
        got = jax.jit(functools.partial(gmm, tiles=tiles, transpose=transpose))(arrays[0], arrays[1],
                                                                                group_sizes)
        routed(got, group, forward, f"forward {tiles} transpose={transpose}")
    gradient_tiled = (tiling.Tiles(64, 64, 64, 2, 1, family='wgmma'),
                      tiling.Tiles(64, 64, 128, 2, 1, family='wgmma'),
                      tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family='wgmma'),
                      tiling.Tiles(128, 256, 64, 2, 1, warpgroups=2, family='wgmma'))
    for tiles in gradient_tiled[turn::2]:
        tgmm = functools.partial(mosaic_tgmm.tgmm, tiles=tiles, out_dtype=jnp.float32, multiprocessors=1,
                                 interpret=grouped_launch.INTERPRETED)
        got = jax.jit(tgmm)(arrays[0], arrays[2], group_sizes)
        for index, admitted in enumerate(kernel_gradient):
            held(got[index], admitted, f"kernel gradient {tiles} of group {index}")


FORMAT = {jnp.bfloat16: BFLOAT16, jnp.float16: FLOAT16, jnp.float32: FLOAT32}


def ends(products, out) -> tuple[np.ndarray, np.ndarray]:
    """The least and greatest value in `out` each element's exact `products` admit (`native_dot_ends`), at
    the lane's flushing (an interpreted kernel's sums are XLA's on the CPU)."""
    return native_dot_ends(products, out, lane().flushes)


def held(got, admitted, label):
    """Every element of `got` a finite value within its products' `admitted` ends (`ends`), as
    `native_dot_holds` holds a native GEMM's output."""
    got = np.asarray(got, np.float64)
    low, high = admitted
    found = np.isfinite(got) & (got >= low) & (got <= high)
    assert np.all(found), f"{label}: {np.size(found) - np.count_nonzero(found)} elements past their products"


def routed(got, group, admitted, label):
    """A grouped product's routed rows held to their products' `admitted` ends (`held`), its unrouted rows
    zero."""
    got = np.asarray(got, np.float64)
    assert not np.any(got[group < 0]), f"{label}: an unrouted row is not zero"
    held(got[group >= 0], admitted, label)


def test_a_grouped_calls_groups_sharing_one_matrix_read_it_once_and_sum_its_gradient():
    """A grouped call of three groups (40, 0 and 70 rows of 160, the last 50 past them) whose groups read one
    matrix (`[1, 64, 128]`, `templates.gemm.shares_matrix`): its groups its epilogue's coordinates alone, a
    column vector a group added to its rows' products (an adapted read's batch rows'), on XLA's route: every
    routed row its product with the one matrix plus its
    group's vector, and a row past the groups unrouted, its epilogue the last group's vector on no product
    as any grouped call's (`axes.at_rows`, row 17891); the matrix's gradient one sum over the routed rows,
    no gradient a group (none of the rows past them), the rows' theirs (zero past the groups), the vectors'
    each its rows' cotangents' sum; exact (row 17847). A stack of two such layers (`[2, 1, 64, 128]`) read
    at each `layer` alike: every group the layer's one matrix (none the next layer's), its gradient the
    stack's there, zero at the other layer."""
    rng = np.random.default_rng(17847)
    sizes = np.asarray([40, 0, 70], np.int32)
    rows = jnp.asarray(rng.integers(-2, 3, (160, 64)), jnp.bfloat16)
    stack = jnp.asarray(rng.integers(-2, 3, (2, 1, 64, 128)) / 4, jnp.bfloat16)
    vectors = jnp.asarray(rng.integers(-4, 5, (3, 128)) / 4, jnp.float32)
    cotangent = jnp.asarray(rng.integers(-2, 3, (160, 128)), jnp.float32)

    def added(acc, vector):
        return acc + vector

    def call(rows, matrix, vectors, layer):
        hook = Hook(added, (Side(vectors, ("groups", "columns")),))
        with generation.chosen(grouped_matmul="xla"):
            return gemm.gemm(rows, matrix, sizes, epilogue=hook, out_dtype=jnp.float32, layer=layer)

    def stepped(rows, matrix, vectors, layer):
        out, pull = jax.vjp(lambda *operands: call(*operands, layer), rows, matrix, vectors)
        return out, *pull(cotangent)

    routed_rows = int(sizes.sum())
    owner = np.repeat(np.arange(3), sizes)
    every_owner = np.concatenate([owner, np.full(160 - routed_rows, 2)])  # past the groups, the last's
    routed = np.asarray(rows, np.float32)[:routed_rows]
    dy = np.asarray(cotangent)[:routed_rows]
    want_vectors = np.stack([np.asarray(cotangent)[every_owner == group].sum(0) for group in range(3)])
    for layer in (None, 0, 1):
        matrix = stack[0] if layer is None else stack
        with generation.assumed("sm90"):
            got = jax.jit(stepped)(rows, matrix, vectors, None if layer is None else jnp.int32(layer))
        read = np.asarray(stack[layer or 0, 0], np.float32)
        # Every row: a row past the groups no product's, its epilogue the last group's vector (row 17891).
        want_out = (np.concatenate([routed @ read, np.zeros((160 - routed_rows, 128), np.float32)])
                    + np.asarray(vectors)[every_owner])
        want_rows = np.concatenate([dy @ read.T, np.zeros((50, 64), np.float32)])
        summed = (routed.T @ dy)[None]
        want_matrix = summed if layer is None else np.stack(
            [summed if at == layer else np.zeros_like(summed) for at in range(2)])
        out, *grads = (np.asarray(each, np.float32) for each in got)
        for found, expected in zip((out, *grads),
                                   (want_out, want_rows, want_matrix, want_vectors), strict=True):
            np.testing.assert_array_equal(found, expected.astype(np.float32), err_msg=f"layer {layer}")


@pytest.mark.parametrize("named", [None, "xla"])
def test_a_bf16_windows_shared_matrix_is_one_group_on_every_route_its_epilogue_each_groups(named):
    """A lossless bf16 window (`Bf16Window`, `[1, 256, 128]`: one step of its stages, 256 deep) its two
    groups share (40 and 70 rows of 128, the last 18 past them): its product (`gemm.window_product`) on its
    own launch (an H100's, interpreted) and named XLA's alike take its groups as one of the routed rows
    (`templates.gemm.product_sizes`), where
    XLA's ragged dot was handed two groups of one decoded matrix and refused them (row 17892), a row past
    the groups none of it; and `gemm.gemm` of it through an epilogue of a column vector a group reads each
    logical group's vector, a row past the groups the last's; exact."""
    from dew.nn.kernels.formats import Bf16Window

    rng = np.random.default_rng(17892)
    sizes = np.asarray([40, 70], np.int32)
    rows = jnp.asarray(rng.integers(-2, 3, (128, 256)), jnp.bfloat16)
    weights = np.asarray(rng.integers(-4, 5, (1, 256, 128)) / 4, jnp.bfloat16)
    window = Bf16Window.of(weights)
    vectors = jnp.asarray(rng.integers(-4, 5, (2, 128)) / 4, jnp.float32)

    def added(acc, vector):
        return acc + vector

    def call(rows, vectors):
        return gemm.gemm(rows, window, jnp.asarray(sizes), epilogue=Hook(added, (Side(vectors, ("groups",
                         "columns")),)), out_dtype=jnp.float32, interpret_on_cpu=True)

    def product(rows):
        return gemm.window_product(rows, window, jnp.asarray(sizes), out_dtype=jnp.float32,
                                   interpret_on_cpu=True)

    chosen = contextlib.nullcontext() if named is None else generation.chosen(grouped_matmul=named)
    with generation.assumed("sm90"), chosen, generation.routes() as seen:
        got = np.asarray(jax.jit(product)(rows)), np.asarray(jax.jit(call)(rows, vectors))
    assert any(route.kernel == (named or "mosaic") for route in seen), seen
    routed = int(sizes.sum())
    owner = np.concatenate([np.repeat(np.arange(2), sizes), np.full(128 - routed, 1)])
    products = np.concatenate([np.asarray(rows, np.float32)[:routed] @ np.asarray(weights[0], np.float32),
                               np.zeros((128 - routed, 128), np.float32)])
    for found, want in zip(got, (products, products + np.asarray(vectors)[owner]), strict=True):
        np.testing.assert_array_equal(found, want)


@pytest.mark.parametrize("kernel", ["rime", "xla"])
def test_a_grouped_call_of_a_bank_neither_a_matrix_a_group_nor_shared_is_refused(kernel):
    """A grouped call of three groups over a bank of two matrices or of four, or a stack's layer of two, is
    refused on every route before any route is taken for it (`templates.gemm.layer_matrices`: a matrix a
    group, or one they share); one matrix is the groups' shared one (row 17847)."""
    sizes = np.asarray([2, 3, 3], np.int32)
    rows = jax.ShapeDtypeStruct((8, 16), jnp.bfloat16)
    for bank, layer in (((2, 16, 32), None), ((4, 16, 32), None), ((2, 2, 16, 32), 0)):
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel),
              generation.routes() as found, pytest.raises(ValueError)):
            jax.eval_shape(lambda x, w, layer=layer: gemm.gemm(
                x, w, sizes, layer=None if layer is None else jnp.int32(layer), out_dtype=jnp.bfloat16),
                rows, jax.ShapeDtypeStruct(bank, jnp.bfloat16))
        assert not found, (bank, found)


def test_a_16_bit_products_stated_dot_algorithm_reaches_xla():
    """`gemm.gemm`'s `xla` arm: where a precision level on 16-bit operands is the default product, a stated
    algorithm reaches XLA as stated, not as the default product: `F16_F16_F16` over rows whose sum a float16
    accumulator loses (2048 + 1 + ... - 2048: 6 in float32, less in float16, by its order) runs, or is
    refused, as XLA's own dot of that algorithm does (XLA:CPU's elemental emitter takes it), the algorithm
    stated in Dew's program."""
    from dew.nn import programs

    preset = jax.lax.DotAlgorithmPreset

    def through_dew(x, w, algorithm, out_dtype):
        with generation.chosen(grouped_matmul="xla"):
            return gemm.gemm(x, w, out_dtype=out_dtype, precision=algorithm)

    def xla_own(x, w, algorithm, out_dtype):
        return jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), precision=algorithm,
                                   preferred_element_type=out_dtype)

    # On this CPU whatever the lane's default device.
    with on_the_host():
        x, w = jnp.asarray([[2048.0] + [1.0] * 6 + [-2048.0]], jnp.float16), jnp.ones((8, 1), jnp.float16)
        outcomes = []
        for arm in (xla_own, through_dew):
            try:
                outcomes.append(np.asarray(jax.jit(arm, static_argnums=(2, 3))(x, w, preset.F16_F16_F16,
                                                                               jnp.float16)).tolist())
            except jax.errors.JaxRuntimeError as refused:
                outcomes.append(str(refused).splitlines()[0])
        assert outcomes[0] == outcomes[1], outcomes
        stated = jax.make_jaxpr(through_dew, static_argnums=(2, 3))(x, w, preset.F16_F16_F16, jnp.float16)
        dots = [eqn.params.get("precision") for eqn in programs.equations(stated.jaxpr)
                if eqn.primitive.name == "dot_general"]
        assert preset.F16_F16_F16 in dots, dots
        rng = np.random.default_rng(0)
        xb, wb = (jnp.asarray(rng.normal(size=shape), jnp.bfloat16) for shape in ((4, 64), (64, 8)))
        def run(arm):
            return np.asarray(jax.jit(arm, static_argnums=(2, 3))(xb, wb, preset.BF16_BF16_F32, jnp.float32))

        np.testing.assert_array_equal(run(through_dew), run(xla_own))


def _combined_down(seed: int, tokens: int = 64) -> tuple:
    """A mixture's down projection's operands: `tokens` of 2 routes each (their order and table), a slot's
    gate and up of 64, three experts' 64 -> 32 down matrices, the routes' weights and the tokens'
    cotangent."""
    top_k, hidden, width = 2, 64, 32
    draw = np.random.default_rng(seed)
    order = jnp.asarray(draw.permutation(tokens * top_k), jnp.int32)
    table = jnp.argsort(order).astype(jnp.int32).reshape(tokens, top_k)
    gate, up = (jnp.asarray(draw.standard_normal((tokens * top_k, hidden)), jnp.bfloat16) for _ in range(2))
    down = jnp.asarray(draw.standard_normal((3, hidden, width)) / 8, jnp.bfloat16)
    weights = jnp.asarray(draw.random((tokens, top_k)), jnp.float32)
    cotangent = jnp.asarray(draw.standard_normal((tokens, width)), jnp.float32)
    return order, table, gate, up, down, weights, cotangent


COMBINED_SIZES = (40, 48, 40)
"""`_combined_loss`'s experts' slots, groups starting mid-tile."""


def _combined_loss(order, table, cotangent, sizes: tuple = COMBINED_SIZES):
    """`_combined_down`'s down projection of a gated product its prologue (`activations.gated_hook`, the up
    its side) over three experts' `sizes` slots (by default 40, 48 and 40, `COMBINED_SIZES`), its rows
    weighed and summed into their tokens (`combined.Combined`), against `cotangent`: a function of the gate,
    up, matrices and weights."""
    from dew.nn.activations import gated_hook
    from dew.nn.kernels.combined import Combined

    def loss(gate, up, down, weights):
        scales = jax.lax.stop_gradient(weights.ravel()[order])
        prologue = Hook(gated_hook("swiglu"), (Side(up, ("rows", "depth")),))
        out = gemm.gemm(gate, down, jnp.asarray(sizes, jnp.int32), prologue=prologue,
                        out_dtype=jnp.bfloat16, scatter=Combined(order, table, weights, scales))
        return jnp.sum(out.astype(jnp.float32) * cotangent)

    return loss


def test_a_combined_down_projections_gated_product_pulls_back_on_the_rows_launch_as_xla_does():
    """Row 16796: a mixture's down projection of a gated product its prologue (`activations.gated_hook`, the
    up its side), its rows weighed and summed into their tokens (`combined.Combined`, whose reverse pulls the
    prologue back apart, `gemm._prologue_cotangents`), differentiated: the prologue's pullback on the rows'
    launch (`pulled.PULLED`, the fused epilogue's arithmetic, `hooks.PulledPrologue`) gives every gradient
    bitwise as XLA's fusion of the same VJP does, the gate's, the up's, the matrices' and the weights'."""
    order, table, gate, up, down, weights, cotangent = _combined_down(16796)
    loss = _combined_loss(order, table, cotangent)

    found = {}
    for named in ("pallas", "xla"):
        with generation.assumed("sm90", interpreted=True), generation.chosen(prologue_pullback=named), \
                generation.routes() as routes:
            found[named] = jax.grad(loss, argnums=(0, 1, 2, 3))(gate, up, down, weights)
        taken = [each.kernel for each in routes if each.choice is generation.Choice.PROLOGUE_PULLBACK]
        assert taken == [named], taken
    for ours, theirs in zip(found["pallas"], found["xla"], strict=True):
        np.testing.assert_array_equal(np.asarray(ours, np.float32), np.asarray(theirs, np.float32))


def _converted(rows):
    """FP8 rows converted to bf16 in a column-local prologue, each entry its own."""
    return rows.astype(jnp.bfloat16)


def test_a_combined_products_8bit_rows_converted_in_their_prologue_pull_back_on_either_route():
    """Row 16796: a mixture's down projection of FP8 rows a column-local prologue converts to bf16, its
    products at bf16 compute, summed into their tokens (`combined.Combined`): its pullback's selector reads
    each operand's storage dtype (`pulled.PulledCase.dtypes`), where promoting an 8-bit row beside a bf16
    cotangent raised before either route was chosen, so it takes XLA's pullback, named or not, every gradient
    alike; a call naming the rows' launch, which reads no 8-bit rows, is refused, not handed to XLA (row
    17309)."""
    from dew.nn.kernels.combined import Combined
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    tokens, top_k, hidden, width = 8, 2, 64, 32
    sizes = jnp.asarray([5, 6, 5], jnp.int32)
    draw = np.random.default_rng(16797)
    order = jnp.asarray(draw.permutation(tokens * top_k), jnp.int32)
    table = jnp.argsort(order).astype(jnp.int32).reshape(tokens, top_k)
    rows = jnp.asarray(draw.standard_normal((tokens * top_k, hidden)), jnp.float8_e4m3fn)
    down = jnp.asarray(draw.standard_normal((3, hidden, width)) / 8, jnp.bfloat16)
    weights = jnp.asarray(draw.random((tokens, top_k)), jnp.float32)
    cotangent = jnp.asarray(draw.standard_normal((tokens, width)), jnp.float32)

    def loss(rows, down, weights):
        scales = jax.lax.stop_gradient(weights.ravel()[order])
        out = gemm.gemm(rows, down, sizes, prologue=Hook(ColumnLocal(_converted, rows_local=True)),
                        compute=jnp.bfloat16, out_dtype=jnp.bfloat16,
                        scatter=Combined(order, table, weights, scales))
        return jnp.sum(out.astype(jnp.float32) * cotangent)

    found = {}
    for named in (None, "xla"):
        with generation.assumed("sm90", interpreted=True), generation.chosen(prologue_pullback=named), \
                generation.routes() as routes:
            found[named] = jax.grad(loss, argnums=(0, 1, 2))(rows, down, weights)
        taken = {each.kernel for each in routes if each.choice is generation.Choice.PROLOGUE_PULLBACK}
        assert taken <= {"xla"}, taken
    for ours, theirs in zip(found[None], found["xla"], strict=True):
        np.testing.assert_array_equal(np.asarray(ours, np.float32), np.asarray(theirs, np.float32))
    with generation.assumed("sm90", interpreted=True), generation.chosen(prologue_pullback="pallas"), \
            pytest.raises(KernelRefused):
        jax.grad(loss, argnums=(0, 1, 2))(rows, down, weights)


def test_a_dense_products_prologue_reading_other_rows_pulls_back_whole():
    """Row 17305: a dense product on a B200 (interpreted) whose prologue centres its operand across the rows,
    its operand preformed (`gemm`'s `applied`, so no tile of the product ran the prologue), differentiated:
    its pullback reads every row's entries, which no tile of the rows' launch holds (its whole program
    restricts to no entry, `locality.RowProgram.cell`), so XLA's pullback runs it (a row a program gave
    zeros), every gradient as a call naming XLA's has it, and a call naming the rows' launch is refused."""
    from dew.nn.kernels.selection import KernelRefused

    draw = np.random.default_rng(17305)
    x = jnp.asarray(draw.standard_normal((256, 128)), jnp.bfloat16)
    w = jnp.asarray(draw.standard_normal((128, 64)) / 8, jnp.bfloat16)
    cotangent = jnp.asarray(draw.standard_normal((256, 64)), jnp.float32)

    def centred(rows):
        return (rows.astype(jnp.float32) - jnp.mean(rows.astype(jnp.float32), axis=0)).astype(rows.dtype)

    def loss(x, w):
        out = gemm.gemm(x, w, prologue=Hook(centred), applied=jax.lax.stop_gradient(centred(x)),
                        out_dtype=jnp.float32)
        return jnp.sum(out * cotangent)

    found = {}
    for named in (None, "xla"):
        with generation.assumed("sm100", interpreted=True), generation.chosen(prologue_pullback=named), \
                generation.routes() as routes:
            found[named] = jax.grad(loss, argnums=(0, 1))(x, w)
        taken = {each.kernel for each in routes if each.choice is generation.Choice.PROLOGUE_PULLBACK}
        assert taken <= {"xla"}, taken
    assert float(jnp.max(jnp.abs(found["xla"][0].astype(jnp.float32)))) > 0
    for ours, theirs in zip(found[None], found["xla"], strict=True):
        np.testing.assert_array_equal(np.asarray(ours, np.float32), np.asarray(theirs, np.float32))
    with generation.assumed("sm100", interpreted=True), generation.chosen(prologue_pullback="pallas"), \
            pytest.raises(KernelRefused):
        jax.grad(loss, argnums=(0, 1))(x, w)


def test_a_prologue_of_its_row_count_pulls_back_on_the_rows_launch_as_its_whole_vjp():
    """Row 16796: the rows' launch (`pulled.launched`, the pullback a down projection's input gradient runs
    apart, or a named CUTLASS product's, whose launch takes no epilogue) of a prologue scaling its operand by
    its row count, a constant of the whole operand's shape, on a B200 (interpreted): it runs the pullback's
    whole program restricted to each tile (`locality.RowProgram`), so each gradient divides by the call's
    256 rows, bitwise the whole VJP's, where a pullback traced again at a tile's rows divided by the
    tile's."""
    from dew.nn.kernels.templates.gemm import pulled

    draw = np.random.default_rng(16796)
    x, d = (jnp.asarray(draw.standard_normal((256, 128)), jnp.bfloat16) for _ in range(2))

    def averaged(rows):
        return (rows.astype(jnp.float32) / rows.shape[0]).astype(rows.dtype)

    with generation.assumed("sm100", interpreted=True), generation.routes() as routes:
        found = jax.jit(lambda d, x: pulled.launched(averaged, jnp.bfloat16, d, x, (), None))(d, x)
    taken = {each.kernel for each in routes if each.choice is generation.Choice.PROLOGUE_PULLBACK}
    assert taken == {"pallas"} and found is not None, taken
    (expected,) = jax.vjp(averaged, x)[1](d)
    np.testing.assert_array_equal(np.asarray(found[0], np.float32), np.asarray(expected, np.float32))


def test_a_gated_experts_pullback_lowers_once_however_many_layers_call_it():
    """Row 17311: a B200 step's gated experts layers, two of one shape, their gated products' pullbacks on
    the rows' launch, lowered for the GPU: the launch lowered once (`pulled._pulled`, `tuning.lowered_once`,
    its hook a key), where each layer built and lowered a Triton kernel of its own, none keyed."""
    import kernel_compile

    from dew.nn import moe
    from dew.nn.kernels import lowered

    rows, depth, width, experts = 8192, 512, 256, 16
    sizes = jnp.full((experts,), rows // experts, jnp.int32)
    shapes = (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
              *(jax.ShapeDtypeStruct((experts, depth, width), jnp.bfloat16),) * 2,
              jax.ShapeDtypeStruct((experts, width, depth), jnp.bfloat16))

    def pullbacks(count: int) -> int:
        def loss(x, gate, up, down):
            outs = [moe.gated_experts(x * (layer + 1), gate, up, down, sizes, jnp.bfloat16, "auto", None,
                                      "swiglu", None) for layer in range(count)]
            return sum(jnp.sum(out.astype(jnp.float32)) for out in outs)

        with generation.chosen(prologue_pullback="pallas"):
            program = kernel_compile.lowered_for(jax.grad(loss, argnums=(0, 1, 2, 3)), shapes, "sm100")
        return len([call for call in lowered.kernel_calls(program) if "prologue_pullback" in call.name])

    one = pullbacks(1)
    assert one > 0 and pullbacks(2) == one


def test_a_pullback_run_outside_its_named_scope_keeps_its_named_route():
    """Row 16796: a mixture's down projection of a gated product its prologue, summed into its tokens
    (`combined.Combined`, whose reverse pulls the prologue back apart), its VJP formed where a block names
    XLA's prologue pullback and its returned pullback called past the block: the reverse keeps the named
    route (`gemm._grouped_bound`, the product's and the pullback's choices held at the derivative's
    boundary), where it decided again where it ran and took the rows' launch."""
    from dew.nn.activations import gated_hook
    from dew.nn.kernels.combined import Combined

    sizes = jnp.asarray([5, 6, 5], jnp.int32)
    order, table, gate, up, down, weights, cotangent = _combined_down(16798)

    def projected(gate, up):
        scales = weights.ravel()[order]
        prologue = Hook(gated_hook("swiglu"), (Side(up, ("rows", "depth")),))
        return gemm.gemm(gate, down, sizes, prologue=prologue, out_dtype=jnp.bfloat16,
                         scatter=Combined(order, table, weights, scales))

    with generation.assumed("sm90", interpreted=True):
        with generation.chosen(prologue_pullback="xla"):
            _, pull = jax.vjp(projected, gate, up)
        with generation.routes() as routes:
            jax.block_until_ready(pull(cotangent.astype(jnp.bfloat16)))
    taken = [each.kernel for each in routes if each.choice is generation.Choice.PROLOGUE_PULLBACK]
    assert taken == ["xla"], taken


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("axes", ["explicit", "explicit-beside-auto", "auto"])
def test_a_pullbacks_rows_split_across_devices_take_the_rows_launch_each_shard_its_own(axes):
    """Rows 16796 and 17491: the prologue pullback's rows launch (`pulled.launched`) on devices whose axes
    split its operands' rows: an Explicit axis, alone or beside an Auto one, or the public default's Auto
    data axis alone, the rows laid as a call's rows lie (`sharding.rows_on_mesh`: their type's Explicit
    axes and the Auto ones the residual stream's layout lays rows by, `DEFAULT_RULES`): each shard pulls
    back its own rows (`sharding.manual_map`, the grouped row mask split along the rows alone), the route
    the rows launch, every cotangent bitwise one device's and typed as its operand is; operands an Explicit
    type places apart (the cotangent split, the rows whole) leave the pullback to XLA (None)."""
    from flax import linen as nn
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn.activations import gated_hook
    from dew.nn.kernels.templates.gemm import pulled

    draw = np.random.default_rng(16799)
    d, gate, up = (jnp.asarray(draw.standard_normal((16, 64)), jnp.bfloat16) for _ in range(3))
    sizes = jnp.asarray([5, 6, 3], jnp.int32)  # two rows past the routed ones

    def pulled_back(d, gate, up):
        return pulled.launched(gated_hook("swiglu"), jnp.bfloat16, d, gate, (up,), sizes)

    devices = np.asarray(jax.devices()[:4])
    mesh, axis = {"explicit": (Mesh(devices[:2], ("fsdp",), axis_types=(AxisType.Explicit,)), "fsdp"),
                  "explicit-beside-auto": (Mesh(devices.reshape(2, 2), ("fsdp", "data"),
                                                axis_types=(AxisType.Explicit, AxisType.Auto)), "fsdp"),
                  "auto": (Mesh(devices[:2], ("data",), axis_types=(AxisType.Auto,)), "data")}[axes]
    with generation.assumed("sm90", interpreted=True):
        alone = jax.jit(pulled_back)(d, gate, up)
        rows = NamedSharding(mesh, PartitionSpec(axis, None))
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), generation.routes() as routes:
            split = [jax.device_put(each, rows) for each in (d, gate, up)]
            together = jax.jit(pulled_back)(*split)
            apart = None if axes == "auto" else jax.eval_shape(pulled_back, split[0], gate, up)
    taken = {each.kernel for each in routes if each.choice is generation.Choice.PROLOGUE_PULLBACK}
    assert apart is None and "pallas" in taken, (apart, taken)
    for got, want in zip(together, alone, strict=True):
        assert jax.typeof(got).sharding.spec == jax.typeof(split[1]).sharding.spec, jax.typeof(got)
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))


@pytest.mark.mesh(devices=2)
def test_a_pullback_of_a_prologue_reading_its_mesh_on_the_rows_launch_is_its_whole_vjps():
    """Row 16796: a prologue scaling its operand by its mesh's fsdp extent (`jax.sharding.get_abstract_mesh`),
    one branching on its rows' own Explicit split (their type's), and one branching on the axes a checked
    map's body varies its rows over (their manual axis type), pulled back on the rows' launch
    (`pulled.launched`) over two Explicit fsdp devices splitting its rows, the last within the map: its whole
    program traced in its caller's mesh on the operands' own abstract values (`RowProgram.placed`,
    `forms.typed`), the payload-preserving placements alone set aside for its tiles (`locality._preserves`),
    so each gradient is the whole VJP's, where a program traced on no mesh scaled by one and one on unplaced
    operands took the other branch; within the map, the launch's program read its rows varying, where one
    traced on invariant operands read them not. That one is traced alone: an interpreted launch within a
    checked map runs none (the interpreter's bounded loads pad a varying block with an invariant zero)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.kernels.templates.gemm import pulled

    draw = np.random.default_rng(16797)
    x, d = (jnp.asarray(draw.standard_normal((16, 64)), jnp.bfloat16) for _ in range(2))
    read = []

    def shared(rows):
        extent = jax.sharding.get_abstract_mesh().shape.get("fsdp", 1)
        return (rows.astype(jnp.float32) / extent).astype(rows.dtype)

    def placed(rows):
        # A branch on the rows' own placement (their type's Explicit split), doubling them where split.
        split = tuple(jax.typeof(rows).sharding.spec)[:1] == ("fsdp",)
        return (rows.astype(jnp.float32) * (2.0 if split else 1.0)).astype(rows.dtype)

    def varied(rows):
        # A branch on the axes a map's body varies the rows over, tripling them where they vary.
        varying = "fsdp" in jax.typeof(rows).manual_axis_type.varying
        read.append(varying)
        return (rows.astype(jnp.float32) * (3.0 if varying else 1.0)).astype(rows.dtype)

    def mapped(d, x):
        return pulled.launched(varied, jnp.bfloat16, d, x, (), None)

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",), axis_types=(AxisType.Explicit,))
    with generation.assumed("sm90", interpreted=True), jax.set_mesh(mesh), generation.routes() as routes:
        rows = NamedSharding(mesh, PartitionSpec("fsdp", None))
        x, d = (jax.device_put(each, rows) for each in (x, d))
        pulls = [(jax.jit(lambda d, x, fn=fn: pulled.launched(fn, jnp.bfloat16, d, x, (), None))(d, x),
                  jax.jit(lambda x, d, fn=fn: jax.vjp(fn, x)[1](d))(x, d)[0]) for fn in (shared, placed)]
        split = PartitionSpec("fsdp", None)
        with generation.routes() as within:
            jax.make_jaxpr(jax.shard_map(mapped, in_specs=(split, split), out_specs=split))(d, x)
    # A nested scope reports to its enclosing one: `routes` holds the map's route besides the others'.
    pullback = generation.Choice.PROLOGUE_PULLBACK
    taken, mapped_taken = ({each.kernel for each in seen if each.choice is pullback}
                           for seen in (routes, within))
    assert taken == mapped_taken == {"pallas"} and all(found is not None for found, _ in pulls), taken
    assert read and all(read), read
    for found, expected in pulls:
        np.testing.assert_array_equal(np.asarray(found[0], np.float32), np.asarray(expected, np.float32))


@pytest.mark.mesh(devices=8)
def test_a_ragged_products_portable_route_places_its_output_on_an_explicit_mesh():
    """`xla_products.ragged_placement`: JAX infers no placement for a ragged dot, so each states its own.
    Integers, so exact against the unplaced program; the route a fused producer's analysis replays."""
    from dew.distributed.placement import MeshSpec

    rng = np.random.default_rng(23)
    tokens = jnp.asarray(rng.integers(-3, 4, size=(64, 32)), jnp.float32)
    kernel = jnp.asarray(rng.integers(-3, 4, size=(2, 32, 16)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, size=(64, 16)), jnp.float32)

    def products(tokens, cotangent, sizes):
        forward, pull = jax.vjp(lambda t, k: gemm.gemm(t, k, sizes, out_dtype=jnp.float32), tokens, kernel)
        return (forward, *pull(cotangent), gemm.gemm_t(tokens, cotangent, sizes, out_dtype=jnp.float32))

    sizes = jnp.asarray([40, 24], jnp.int32)
    expected = jax.jit(products)(tokens, cotangent, sizes)
    mesh = MeshSpec(explicit=("data",)).build(jax.devices()[:8])
    with jax.set_mesh(mesh):
        rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data", None))
        split = jax.jit(products)(jax.device_put(tokens, rows), jax.device_put(cotangent, rows), sizes)
        forward, input_gradient, kernel_gradient, gradient = split
        assert jax.typeof(forward).sharding.spec[0] == "data"
        assert jax.typeof(input_gradient).sharding.spec[0] == "data"
        for whole_sum in (kernel_gradient, gradient):
            assert all(entry is None for entry in jax.typeof(whole_sum).sharding.spec)
        whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        replicated = jax.jit(products)(jax.device_put(tokens, whole), jax.device_put(cotangent, whole), sizes)
    # Only the counts carry the mesh here. Both directions still need an Explicit output placement.
    counted = jax.jit(products)(tokens, cotangent, jax.device_put(sizes, whole))
    for found in (split, replicated, counted):
        for got, want in zip(found, expected, strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    empty = jax.jit(products)(tokens[:0], cotangent[:0], jnp.zeros((2,), jnp.int32))
    for got, want in zip(empty, (cotangent[:0], tokens[:0], jnp.zeros_like(kernel), jnp.zeros_like(kernel)),
                         strict=True):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


