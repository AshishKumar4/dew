"""Grouped GEMM: Hopper's `dew.nn.kernels.templates.gemm.mosaic_gpu` held to check 2's native GEMM
contract (tests/native_certificates.py); the MoE dispatcher; `dew.nn.kernels.templates.cost`."""


import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from certified import lane
from generation_support import COMPILES_ON_CPU, INTERPRETS, here, lowers, on_the_host
from jax.sharding import Mesh
from native_certificates import forward_products, kernel_gradient_products, native_dot_ends
from op_certificates import BFLOAT16, FLOAT16, FLOAT32
from reference_error import assert_as_exact, with_gradients

from dew.nn.kernels import (
    gemm,
    gemm_route,
    generation,
    grouped_cutlass,
    grouped_launch,
    grouped_matmul,
    targets,
    tuning,
)
from dew.nn.kernels.templates import refusals
from dew.nn.kernels.templates.gemm import allocations, mosaic_gpu, mosaic_tgmm, pricing, tiling
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side
from dew.nn.moe import expert_projection

pytestmark = pytest.mark.kernel


SIZES = {"ragged": [0, 70, 1, 100, 0], "one-group": [200], "all-empty": [0, 0, 0], "aligned": [64, 64, 64, 8],
         "unrouted-tail": [3, 0, 120], "tile-boundaries": [100, 0, 128, 129, 3, 40]}


ROWS, DEPTH, WIDTH = 200, 128, 256
"""The rows a draw holds at least (`operands`): its groups' rows where they are more (`tile-boundaries`: 400,
groups that start inside a 128-row tile, end past one, and an empty one between)."""


SEEDS = 8
"""Each site's declared draws (`reference_error.seeds_for` of the plain program on them)."""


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


def _counted_alike(traced, config: tiling.Tiles, walk=None):
    """The classes `pricing.alike` states for `config`, `traced`'s kernels (one at least) counted as every
    place counts them: a product's emission at those classes; a kernel gradient's (`walk`, its launch's)
    launch as its costing counted it (`emission.launched_of`: its work, the warps its issue spreads over, its
    live registers) over the walk, its buffers and grid, where classes not alike keep the busiest
    warpgroup's work and move the warps (rows 16062, 16238)."""
    from dew._rime import facts as cost
    from dew.nn import programs
    from dew.nn.kernels.templates import emission

    alike = pricing.alike(config, pricing.family_of(config, jnp.bfloat16), rewriting=0, tail=False,
                          gradient=None if walk is None else jnp.bfloat16)
    kernels = [each for each in programs.equations(traced.jaxpr.jaxpr)
               if each.primitive in programs.NATIVE_KERNELS]
    assert kernels
    for kernel in kernels:
        if walk is None:
            stated = cost.Stated(steps=4, alike=alike)
            assert emission.emitted_of(kernel, stated) == emission.emitted_of(
                kernel, dataclasses.replace(stated, alike=None)), alike
            continue
        every = walk.stated(*(each.aval for each in (*kernel.invars, *kernel.outvars)))
        (mesh,) = kernel.params["meshes"]
        assert emission.launched_of(kernel) == emission.launched_from(
            emission.emitted_of(kernel, every), every, math.prod(mesh.grid), emission.buffers_of(kernel),
            mosaic=True), alike
    return alike


@INTERPRETS
@pytest.mark.parametrize(("generation_name", "kernel"),
                         [("sm90", "mosaic"), ("sm100", "mosaic"), ("sm90", "xla")],
                         ids=["an H100's launch", "a B200's launch", "XLA's"])
def test_a_grouped_calls_groups_sharing_one_matrix_read_it_once_and_sum_its_gradient(generation_name, kernel):
    """A grouped call of three groups (40, 0 and 70 rows of 160, the last 50 past them) whose groups read one
    matrix (`[1, 64, 128]`, `templates.gemm.shares_matrix`): its groups its epilogue's coordinates alone, a
    column vector a group added to its rows' products (an adapted read's batch rows'). Interpreted as an
    H100's and a B200's launch and as XLA's: every routed row its product with the one matrix plus its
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
        with generation.chosen(grouped_matmul=kernel):
            return gemm.gemm(rows, matrix, sizes, epilogue=hook, out_dtype=jnp.float32, layer=layer,
                             interpret_on_cpu=kernel == "mosaic")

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
        with generation.assumed(generation_name, interpreted=True):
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


def test_a_grouped_calls_shared_matrix_launches_once_and_its_kernel_gradient_is_one_groups():
    """A B300's grouped call whose three groups share one matrix (`shares_matrix`), its epilogue a column
    vector a group, traced with its gradients: its product's launch reads the one matrix (`[1, depth,
    width]`) by its three groups' tables, its kernel gradient's one group of the routed rows (a `[1, depth,
    width]` sum, none a group), and CUTLASS's launch, a group's own matrix each, takes neither (row 17847).
    A pair of shared matrices (a gate's and an up projection's, `paired`) the same, both kernel gradients one
    launch over the routed group (`gemm_route.kernel_gradients_beside`), as a pair a group each takes."""
    from dew.nn.kernels.grouped_cutlass import CutlassGmm

    sizes = np.asarray([256, 256, 512], np.int32)

    def stepped(rows, matrix, vectors, cotangent):
        def call(rows, matrix, vectors):
            hook = Hook(lambda acc, vector: acc + vector, (Side(vectors, ("groups", "columns")),))
            return gemm.gemm(rows, matrix, sizes, epilogue=hook, out_dtype=jnp.bfloat16)
        out, pull = jax.vjp(call, rows, matrix, vectors)
        return out, *pull(cotangent)

    bf16, f32 = (functools.partial(jax.ShapeDtypeStruct, dtype=dtype)
                 for dtype in (jnp.bfloat16, jnp.float32))
    shapes = bf16((1024, 256)), bf16((1, 256, 512)), f32((3, 512)), bf16((1024, 512))
    with generation.assumed("sm103"), tuning.seen() as launched:
        jax.eval_shape(stepped, *shapes)
    products = [each.arguments.arguments for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)
                and each.arguments.arguments["hooks"].epilogue is not None]
    gradients = [each.arguments.arguments for each in launched
                 if isinstance(each.op, grouped_matmul.MosaicTgmm)]
    assert products and all(call["kernel"].shape[0] == 1 and call["sizes"].shape == (3,)
                            for call in products), launched
    assert gradients and all(call["sizes"].shape == (1,) for call in gradients), launched
    assert not any(CutlassGmm.in_contract(each.arguments) for each in launched
                   if isinstance(each.op, grouped_matmul.MosaicGmm)), launched

    def paired(rows, gate, up, cotangent):
        def call(rows, gate, up):
            return gemm.gemm(rows, gate, sizes, paired=up, out_dtype=jnp.bfloat16,
                             out_dtypes=(jnp.bfloat16,) * 2)
        out, pull = jax.vjp(call, rows, gate, up)
        return out, *pull((cotangent, cotangent))

    with generation.assumed("sm103"), tuning.seen() as launched:
        jax.eval_shape(paired, shapes[0], shapes[1], shapes[1], shapes[3])
    gradients = [each.arguments.arguments for each in launched
                 if isinstance(each.op, grouped_matmul.MosaicTgmm)]
    assert gradients and all(call["sizes"].shape == (1,) for call in gradients), launched
    assert any(len(call.get("beside") or ()) == 1 for call in gradients), launched  # both cotangents at once


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "a second shared matrix side by side"])
def test_groups_sharing_a_matrix_no_hook_reads_them_by_take_cutlass_named_as_one_group(monkeypatch, beside):
    """A grouped call whose two groups share its one matrix (`[256, 128]` bf16 rows, a `[1, 128, 128]`
    matrix, groups `[128, 128]`), no hook reading its groups, alone and beside a second matrix they share
    (`[1, 128, 64]`, `beside`: a grouped-query projection's query and key banks), differentiated on an H100
    whose run names CUTLASS (a stand-in wheel's trace, `test_dense._stand_in_cutlass`): its groups one group
    of their routed rows before any route is asked (`gemm._grouped`), so CUTLASS's launches take every
    product and gradient, each reading one group's size, where CUTLASS, a matrix a group, refused the named
    route over its two groups (row 17875), and each product of the pair apart (row 17888)."""
    from reference_error import equations
    from test_dense import _stand_in_cutlass

    _stand_in_cutlass(monkeypatch)
    bf16 = jnp.bfloat16
    sizes = jnp.asarray([128, 128], jnp.int32)

    def stepped(rows, matrix, key, cotangent, key_cotangent):
        if beside:
            outs, pull = jax.vjp(lambda rows, matrix, key: gemm.gemm(rows, matrix, sizes, beside=(key,),
                                                                     out_dtype=bf16), rows, matrix, key)
            return outs, *pull((cotangent, key_cotangent))
        out, pull = jax.vjp(lambda rows, matrix: gemm.gemm(rows, matrix, sizes, out_dtype=bf16), rows, matrix)
        return out, *pull(cotangent)

    shapes = tuple(jax.ShapeDtypeStruct(shape, bf16)
                   for shape in ((256, 128), (1, 128, 128), (1, 128, 64), (256, 128), (256, 64)))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="cutlass"):
        graph = jax.make_jaxpr(stepped)(*shapes)
    calls = [eqn for eqn in equations(graph, platform="cuda") if eqn.primitive.name == "ffi_call"]
    assert {eqn.params["target_name"] for eqn in calls} == {"dew_cutlass_gmm", "dew_cutlass_tgmm"}, calls
    read = {tuple(var.aval.shape) for eqn in calls for var in eqn.invars if var.aval.dtype == jnp.int32}
    assert read == {(1,)}, read


@pytest.mark.parametrize("kernel", ["mosaic", "xla"])
def test_a_bf16_windows_shared_matrix_is_one_group_on_every_route_its_epilogue_each_groups(kernel):
    """A lossless bf16 window (`Bf16Window`, `[1, 256, 128]`: one step of its stages, 256 deep) its two
    groups share (40 and 70 rows of 128, the last 18 past them): its product (`gemm.window_product`) named
    Mosaic GPU's (an H100's, interpreted) and named XLA's alike take its groups as one of the routed rows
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

    with (generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel),
          generation.routes() as seen):
        got = np.asarray(jax.jit(product)(rows)), np.asarray(jax.jit(call)(rows, vectors))
    assert any(route.kernel == kernel for route in seen), seen
    routed = int(sizes.sum())
    owner = np.concatenate([np.repeat(np.arange(2), sizes), np.full(128 - routed, 1)])
    products = np.concatenate([np.asarray(rows, np.float32)[:routed] @ np.asarray(weights[0], np.float32),
                               np.zeros((128 - routed, 128), np.float32)])
    for found, want in zip(got, (products, products + np.asarray(vectors)[owner]), strict=True):
        np.testing.assert_array_equal(found, want)


@pytest.mark.parametrize("kernel", ["mosaic", "xla"])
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


@pytest.mark.parametrize("stored", ["n-major", "k-major"])
def test_a_shared_matrixs_kernel_gradient_keeps_a_prologue_of_rows_on_its_launch(stored):
    """A grouped call of three groups sharing one matrix (`shares_matrix`) whose rows a prologue forms from
    sides of rows and depths alone (a SwiGLU of the gate's and up's products, a gated MLP's down projection),
    its gradient one column tile on an H100 (`_prologue_keeps_launch`'s fused geometry): the kernel gradient
    one launch over the routed group taking the prologue, the rows formed in it rather than in XLA first,
    the matrix stored either way (row 19471's review: stored transposed, its rows were formed first); a
    group's side (none here) alone would ask them formed (row 17847)."""
    transposed = stored == "k-major"
    rows, depth, width = 1024, 512, 64
    sizes = np.asarray([256, 256, 512], np.int32)

    def gated(gate, up):
        return jax.nn.silu(gate) * up

    def stepped(gate, up, matrix, cotangent):
        def call(gate, up, matrix):
            with generation.chosen(grouped_matmul="mosaic"):
                return gemm.gemm(gate, matrix, sizes, prologue=Hook(gated, (Side(up, ("rows", "depth")),)),
                                 out_dtype=jnp.bfloat16, transpose_rhs=transposed)
        out, pull = jax.vjp(call, gate, up, matrix)
        return out, *pull(cotangent)

    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    with generation.assumed("sm90"), tuning.seen() as launched:
        jax.eval_shape(stepped, bf16((rows, depth)), bf16((rows, depth)),
                       bf16((1, width, depth) if transposed else (1, depth, width)), bf16((rows, width)))
    gradients = [each.arguments.arguments for each in launched
                 if isinstance(each.op, grouped_matmul.MosaicTgmm)]
    assert gradients and all(call["sizes"].shape == (1,) for call in gradients), launched
    assert all(call["hooks"].prologue is not None for call in gradients), launched


def test_a_grouped_derivation_weighs_each_tile_once_a_call():
    """A call's derivations weigh each tile once however many of them ask (its filling areas', its program
    counts', its splits': a cold hybrid step's 448 grouped derivations weighed 64,000 tiles, 45 s of its
    trace), the tile derived the same."""
    import collections

    launch = grouped_matmul.MosaicGmm()
    operands = (jax.ShapeDtypeStruct((2048, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 1024, 2560), jnp.bfloat16), jax.ShapeDtypeStruct((1,), jnp.int32))
    bound = launch.bind(*operands, out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True)
    weighed = collections.Counter()

    def counted(ba, tile, target) -> bool:
        weighed[tile] += 1
        return launch._admits(ba, tile, target)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        target = generation.gpu_target()
        alone = launch._derived(bound, target, candidate=counted)
        weighed.clear()
        twice = tuning.one_call(lambda: [launch._derived(bound, target, candidate=counted)
                                         for _ in range(2)])()
    assert alone is not None and twice == [alone, alone], (alone, twice)
    assert weighed and max(weighed.values()) == 1, weighed.most_common(2)


def test_a_launchs_identity_is_described_once_a_call_under_every_weighing():
    """A launch's identity read within a call under weighings of its own (each call a fused region's
    analysis weighs, `grouped_matmul.weighed`, which no identity reads) describes its arguments once, its
    hooks by what they compute among them: each read described and printed them again, a cold MLA step's
    derivations 1.1M arguments (23 s of its 194 s)."""
    import collections


    described: collections.Counter[str] = collections.Counter()

    class Described(grouped_matmul.MosaicGmm):
        def identified(self, name, value):
            described[name] += 1
            return super().identified(name, value)

    launch = Described()
    operands = (jax.ShapeDtypeStruct((2048, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 1024, 2560), jnp.bfloat16), jax.ShapeDtypeStruct((1,), jnp.int32))
    bound = launch.bind(*operands, out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True)

    def read(target) -> set[str]:
        identities = set()
        for _ in range(3):
            with grouped_matmul.weighed():
                identities.add(refusals._identity(launch, bound, target))
        return identities

    with generation.assumed("sm90"):
        identities = tuning.one_call(read)(generation.gpu_target())
    assert len(identities) == 1 and dict(described) == {"hooks": 1}, (identities, described)


@pytest.mark.parametrize("arch", ["sm90", "sm100"])
def test_a_grouped_call_bounded_by_its_tiles_shape_derives_the_tile_that_bound_as_a_rule_does(arch):
    """A call's derivations bounding its tiles' area below the last tile's, as its filling does (`_filling`,
    `derivation.derived`'s `fits`, each row of tiles placed once a call however many derivations weigh it:
    a cold hybrid step's fillings took 11.6 s of its trace, 3.6 s so), each derive the tile a derivation
    taking that bound as its own rule (`admits`, placing its rows afresh) does."""
    launch = grouped_matmul.MosaicGmm()
    operands = (jax.ShapeDtypeStruct((2048, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((1, 1024, 2560), jnp.bfloat16), jax.ShapeDtypeStruct((1,), jnp.int32))
    bound = launch.bind(*operands, out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True)

    def bounded(target) -> list[tuple]:
        found, tile = [], launch._derived(bound, target)
        while tile is not None:
            area = tile.block_m * tile.block_n
            tile = launch._derived(bound, target, fits=lambda rows, columns, area=area: rows * columns < area)
            found.append((tile, launch._derived(bound, target, admits=lambda each, area=area: (
                each.block_m * each.block_n < area))))
        return found

    with generation.assumed(arch), generation.chosen(grouped_matmul="mosaic"):
        found = tuning.one_call(bounded)(generation.gpu_target())
    assert len(found) > 1 and all(tile == ruled for tile, ruled in found), found


@lowers("sm90")
@pytest.mark.parametrize("launch,trans_rhs", [(grouped_matmul.MosaicGmm(), False),
                                              (grouped_matmul.MosaicGmm(), True),
                                              (grouped_matmul.MosaicTgmm(), None)],
                         ids=["MosaicGmm", "MosaicGmm-transposed", "MosaicTgmm"])
def test_the_hopper_grouped_matmuls_lower_for_an_h100_at_their_tile_and_a_narrow_pin(launch, trans_rhs):
    """`Template.derived`: the interpreter takes kernels Mosaic GPU's layout inference and TMA
    descriptors refuse; the GPU's tile gate runs each one, its places counted alike (`_counted_alike`)."""
    # Rows not a multiple of 8, which a TMA descriptor tiles by.
    rows, depth, width, groups = 2044, 768, 1536, 8
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    sizes, matrices = jax.ShapeDtypeStruct((groups,), jnp.int32), bf16((groups, depth, width))
    if isinstance(launch, grouped_matmul.MosaicTgmm):
        args, options = (bf16((rows, depth)), bf16((rows, width)), sizes), {"out_dtype": "float32"}
    elif trans_rhs:
        args, options = (bf16((rows, width)), matrices, sizes), {"trans_rhs": True}
    else:
        args, options = (bf16((rows, depth)), matrices, sizes), {"trans_rhs": False}
    options = {"out_dtype": "bfloat16", **options, "interpret": False}
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        ba, target = launch.bind(*args, **options), generation.gpu_target()
        derived = launch.derived(ba, target)
        narrow = tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family='wgmma')
        assert derived is not None and launch.legal(ba, narrow, target)
        # The forward on a pair of multiprocessors as well (its matrix's blocks multicast), whatever the
        # derivation picks (row 4491).
        pairs = 1 if isinstance(launch, grouped_matmul.MosaicTgmm) else 2
        paired = dataclasses.replace(narrow, cluster=pairs)
        assert launch.legal(ba, paired, target)
        classed = []
        for config in {derived, narrow, paired}:
            traced = jax.jit(functools.partial(launch.replace(config=config), **options)).trace(*args)
            traced.lower(lowering_platforms=("cuda",))
            walk = None if isinstance(launch, grouped_matmul.MosaicGmm) else mosaic_tgmm.tgmm_walked(
                config, pricing.family_of(config, jnp.bfloat16), rows=rows, m=depth, n=width, groups=groups,
                per=groups, dense=False, whole_steps=False, unstaged=False, interpret=False)
            classed.append(_counted_alike(traced, config, walk))
        assert any(classed), classed  # a tile's consumers, a pair's producers, counted a class at a time


def test_a_gh200_sums_exactly_only_the_grouped_forms_its_ab_qualified():
    """`MosaicGmm`'s `exact_sums`, set where the exactly summed walk prices no slower (row 15359).
    Shapes: the A/B's cell; paired and beside walks were priced for the first output alone (row 15493)."""
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    tokens, kernel, sizes = bf16((300, 128)), bf16((6, 128, 128)), jax.ShapeDtypeStruct((6,), jnp.int32)
    summed = {}
    with generation.assumed(generation.gpu_target("NVIDIA GH200 480GB")):
        for form, extra in (("plain", {}), ("paired", {"paired": kernel}), ("beside", {"beside": (kernel,)})):
            _, arguments, options = grouped_matmul.gmm_call(tokens, kernel, sizes, out_dtype="float32",
                                                            trans_rhs=False, interpret=False, **extra)
            summed[form] = grouped_matmul.MosaicGmm().bind(*arguments, **options).arguments["exact_sums"]
    assert summed == {"plain": True, "paired": False, "beside": False}, summed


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


def cutlass_runs_the_projection_as_exactly_as_xla_where_chosen(sizes, stacked=False, prologued=False):
    """`stacked`: a scanned stack's layer, read from its first (`gemm._grouped`), a pinned launch's slice
    (row 4074). `prologued`: a side CUTLASS forms in XLA before its call (`grouped_cutlass._formed`)."""
    # The wheel is optional: a process without it, or whose wheel holds no kernel for its GPU, runs the
    # template's launches, which the suite checks apart.
    here = generation.gpu_target().generation
    if generation.cutlass_build(generation.gpu_target()) is None:
        pytest.skip(f"no installed dew-cutlass holds kernels for {here}")
    group_sizes = np.asarray(SIZES[sizes], np.int32)

    def draw(seed):
        x, w, dy, _ = operands(SIZES[sizes], jnp.bfloat16, seed)
        weights = np.random.default_rng(seed).uniform(0.5, 1.5, size=(x.shape[0], 1)).astype(np.float32)
        return (*(np.asarray(value, jnp.bfloat16) for value in (x, w)), weights, np.asarray(dy, jnp.bfloat16))

    def scaled(x, w, weights, dtype=jnp.bfloat16):
        return gemm.gemm(x.astype(dtype), w.astype(dtype), jnp.asarray(group_sizes, jnp.int32),
                         prologue=Hook(lambda rows, s: rows * s.astype(rows.dtype),
                                       (Side(weights.astype(dtype), ("rows", None)),)), out_dtype=dtype)

    def projection(implementation, dtype=jnp.bfloat16):
        return lambda x, w: expert_projection(x, w, jnp.asarray(group_sizes, jnp.int32), dtype,
                                              implementation, None)
    # Its build's kernel pinned, as a tuned pick names it: the pin taken as legal for the wheel's one kernel
    # (`_Cutlass.legal`), where a template's shared-memory model, which CUTLASS has none of, raised.
    built = generation.cutlass_build(generation.gpu_target())
    pinned = {grouped_cutlass.CutlassGmm: grouped_cutlass.cutlass_tile(built, jnp.bfloat16)}

    def layer_of_a_stack(x, stack):
        return gemm.gemm(x, stack, jnp.asarray(group_sizes, jnp.int32), layer=jnp.int32(1),
                         out_dtype=jnp.bfloat16)

    def through_cutlass(x, w, weights, dy):
        with generation.chosen(grouped_matmul="cutlass"), tuning.pinned(pinned):
            if prologued:
                return with_gradients(scaled)(x, w, weights, dy)
            if not stacked:
                return with_gradients(projection("pallas"))(x, w, dy)
            # The whole stack differentiated: its other layer's gradient zero, its layer's the projection's.
            out, d_x, d_stack = with_gradients(layer_of_a_stack)(x, jnp.stack([jnp.ones_like(w), w]), dy)
            return out, d_x, d_stack[1], d_stack[0]

    def plain(x, w, weights, dy, dtype=jnp.bfloat16):
        if prologued:
            with generation.chosen(grouped_matmul="xla"):
                return with_gradients(functools.partial(scaled, dtype=dtype))(x, w, weights, dy)
        out, d_x, d_w = with_gradients(projection("xla", dtype))(x, w, dy)
        return (out, d_x, d_w, *((jnp.zeros_like(d_w),) if stacked else ()))

    assert_as_exact(jax.jit(through_cutlass), jax.jit(plain), draw,
                    f"cutlass {sizes}{' stacked' if stacked else ''}{' prologued' if prologued else ''}",
                    seeds=SEEDS,
                    truth_fn=functools.partial(plain, dtype=jnp.float64))


def the_template_sums_16_bit_products_into_fp32_as_exactly_as_xla(depth):
    """`mosaic_gpu`'s sums at the default precision the tensor cores' own, as XLA's (cuBLAS's) are, which
    held a dense kernel gradient at cuBLAS's error from float64 on an A100 and an H100 at depths of
    128 to 2048 (row 4331)."""
    group_sizes = np.asarray([70, 66], np.int32)

    def draw(seed):
        # NumPy's, as a site's draws are: a GPU tier's prepare computes on no device.
        rng = np.random.default_rng(seed)
        return (rng.normal(size=(136, depth)).astype(jnp.bfloat16),
                (rng.normal(size=(2, depth, 256)) / np.sqrt(depth)).astype(jnp.bfloat16),
                rng.normal(size=(136, 256)).astype(np.float32))

    def product(dtype):
        # fp32 out of 16-bit products, float64 out of the truth's, whose cotangent is float64.
        out = jnp.promote_types(dtype, jnp.float32)
        return lambda x, w: gemm.gemm(x.astype(dtype), w.astype(dtype), group_sizes, out_dtype=out)

    def through_template(x, w, dy):
        with generation.chosen(grouped_matmul="mosaic"):
            return with_gradients(product(jnp.bfloat16))(x, w, dy)

    def through_xla(x, w, dy):
        with generation.chosen(grouped_matmul="xla"):
            return with_gradients(product(jnp.bfloat16))(x, w, dy)

    assert_as_exact(jax.jit(through_template), jax.jit(through_xla), draw,
                    f"16-bit products into fp32 {depth}", seeds=SEEDS,
                    truth_fn=with_gradients(product(jnp.float64)))


def the_template_takes_a_gpt_oss_width_as_exactly_as_xla():
    """`mosaic_gpu` at gpt-oss-120b's 2880 (every dividing tile width an odd multiple of 64); odd groups'
    last tiles store a one-row rung (an A100's in a row's layout, `swizzling.copied`: row 4474)."""
    group_sizes = np.asarray([67, 69], np.int32)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return tuple(np.asarray(values).astype(jnp.bfloat16)
                     for values in (rng.normal(size=(136, 256)), rng.normal(size=(2, 256, 2880)) / 16,
                                    rng.normal(size=(136, 2880))))

    def projection(implementation, dtype=jnp.bfloat16):
        return with_gradients(lambda x, w: expert_projection(x, w, group_sizes, dtype, implementation, None))

    def through_template(x, w, dy):
        with generation.chosen(grouped_matmul="mosaic"):
            return projection("pallas")(x, w, dy)

    assert_as_exact(jax.jit(through_template), jax.jit(projection("xla")), draw, "template gpt-oss width",
                    seeds=SEEDS, truth_fn=projection("xla", jnp.float64))


@INTERPRETS
def test_products_joined_along_their_depths_walk_in_place_on_par_with_float64():
    """`gemm.joined_depths`: a base product and its adapter's (a LoRA projection's) summed in one launch
    walking each in place (`chained.joined_in_place`, its route asked as `_launch_route` asks it), on par with
    their depths joined into XLA's product (check 1) against float64 (row 1304)."""
    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(256, 128)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(128, 256)) / 8, jnp.bfloat16),
                jnp.asarray(rng.normal(size=(256, 64)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(64, 256)) / 8, jnp.bfloat16))

    def joined(kernel, dtype=jnp.bfloat16):
        def run(x, w, a, b):
            products = [(x.astype(dtype), w.astype(dtype)), (a.astype(dtype), b.astype(dtype))]
            with generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel):
                return gemm.joined_depths(products, out_dtype=dtype, interpret_on_cpu=True)
        return run

    with tuning.seen() as launched:
        jax.eval_shape(joined("mosaic"), *draw(0))
    walks = [bool(each.arguments.arguments["chained"]) for each in launched
             if isinstance(each.op, grouped_matmul.MosaicGmm)]
    assert walks == [True], launched
    assert_as_exact(jax.jit(joined("mosaic")), jax.jit(joined("xla")), draw, "products joined in place",
                    seeds=SEEDS, truth_fn=joined("xla", jnp.float64))


@pytest.mark.parametrize("hooked", [False, True], ids=["plain", "epilogue"])
@pytest.mark.parametrize(("generation_name", "gradient"), [("sm90", False), ("sm100", False), ("sm90", True)],
                         ids=["sm90", "sm100", "sm90-kernel-gradient"])
def test_an_fp32_products_parts_are_one_launch_on_par_with_float64(generation_name, gradient, hooked):
    """An fp32 product asked at the highest precision runs as its operands' bf16 parts in one launch, its
    epilogue on the whole sum, on par with XLA's fp32 product against float64 (check 1, row 16795): an
    H100's launch forms them (`mosaic_gpu.formed_count`: its fp32 rows, read once, formed in registers a
    step beside its matrix's streamed parts; a kernel gradient's, each consumer its share of a step's rows
    and the whole cotangent, `mosaic_tgmm._formed_stages`); a B200's, whose products issue apart from its
    consumers, runs their six terms joined end to end along their depth (`gemm._in_parts`; a launch a term
    had written the fp32 sum and read it back each)."""
    sizes = jnp.asarray([96, 160], jnp.int32)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(256, 128)), jnp.float32),
                jnp.asarray(rng.normal(size=(256, 256) if gradient else (2, 128, 256)) / 8, jnp.float32))

    def product(kernel, dtype=jnp.float32):
        def run(x, w):
            options = {"out_dtype": dtype, "precision": jax.lax.Precision.HIGHEST, "interpret_on_cpu": True}
            with generation.assumed(generation_name), generation.chosen(grouped_matmul=kernel):
                if gradient:
                    return gemm.gemm_t(x.astype(dtype), w.astype(dtype), sizes,
                                       epilogue=jnp.tanh if hooked else None, **options)
                return gemm.gemm(x.astype(dtype), w.astype(dtype), sizes,
                                 epilogue=Hook(jnp.tanh) if hooked else NO_HOOK, **options)
        return run

    with tuning.seen() as launched:
        jax.eval_shape(product("mosaic"), *draw(0))
    op = grouped_matmul.MosaicTgmm if gradient else grouped_matmul.MosaicGmm
    rows = [(each.arguments.arguments["tokens"].shape[1], each.arguments.arguments["tokens"].dtype)
            for each in launched if isinstance(each.op, op)]
    assert rows == {"sm90": [(128, jnp.float32)], "sm100": [(6 * 128, jnp.bfloat16)]}[generation_name], rows
    assert_as_exact(jax.jit(product("mosaic")), jax.jit(product("xla")), draw, "fp32 parts in one launch",
                    seeds=SEEDS, truth_fn=product("xla", jnp.float64))


@pytest.mark.parametrize(("matrix", "terms"), [(jnp.float32, 3), (jnp.bfloat16, 1)], ids=["fp32", "bf16"])
def test_an_fp32_product_of_bf16_rows_splits_its_matrix_alone(matrix, terms):
    """An fp32 product at the highest precision of rows arriving in bf16 (a norm's bf16 output the product
    widens to its `compute`) splits only what its operands' own dtypes need into bf16 parts, its rows one
    part, none of their zero parts stored: an fp32 matrix's three terms, a B200's joined walk reading three of
    its 128-deep rows' copies, not six; a bf16 matrix's one bf16 product, still the template's launch. Each
    on par with XLA's fp32 product against float64 (check 1)."""
    sizes = jnp.asarray([96, 160], jnp.int32)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(256, 128)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(2, 128, 256)) / 8, matrix))

    def product(kernel, dtype=jnp.float32):
        def run(x, w):
            with generation.assumed("sm100"), generation.chosen(grouped_matmul=kernel):
                # The matrix in its own dtype; float64's truth widens both.
                w = w if dtype == jnp.float32 else w.astype(dtype)
                return gemm.gemm(x, w, sizes, compute=dtype, out_dtype=dtype,
                                 precision=jax.lax.Precision.HIGHEST, interpret_on_cpu=True)
        return run

    with tuning.seen() as launched:
        jax.eval_shape(product("mosaic"), *draw(0))
    rows = [(each.arguments.arguments["tokens"].shape[1], each.arguments.arguments["tokens"].dtype)
            for each in launched if isinstance(each.op, grouped_matmul.MosaicGmm)]
    assert rows == [(terms * 128, jnp.bfloat16)], rows
    assert_as_exact(jax.jit(product("mosaic")), jax.jit(product("xla")), draw, "bf16 rows' fp32 product",
                    seeds=SEEDS, truth_fn=product("xla", jnp.float64))


@COMPILES_ON_CPU
def test_an_fp32_products_formed_parts_compile_within_an_h100s_resources():
    """`mosaic_gpu.formed_count` on a compile-only H100: a mixture's expert projection at the highest
    precision and its input and kernel gradients, each one launch forming its fp32 operands' bf16 parts (row
    16795), within its shared memory and registers."""
    import fla_gdn_support as support
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    rows, depth, width, experts = 4096, 2048, 512, 8
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)

    def step(x, w, dy):
        sizes = jnp.full((experts,), rows // experts, jnp.int32)
        def projected(x, w):
            return gemm.gemm(x, w, sizes, out_dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST)
        out, pull = jax.vjp(projected, x, w)
        return out, *pull(dy)

    operands = shaped((rows, depth)), shaped((experts, depth, width)), shaped((rows, width))
    with generation.chosen(grouped_matmul="mosaic"):
        found = compile_mosaic_kernels([support.KernelCase("fp32 parts formed", lambda: (step, operands))],
                                       "sm90")
    assert not (failed := mosaic_failures(found)), "\n".join(failed)


def test_cutlass_eligibility_reads_the_wheels_dispatch_for_a_gpu_no_target_names():
    """CUTLASS's eligibility asks the installed wheel how it dispatches a GPU's own compute capability, so a
    GPU no target names (8.7, which the wheel runs as it runs every 8.x) takes the kernels a named GPU of its
    family takes (row 16562: a whitelist of the named generations refused it)."""
    wheel = pytest.importorskip("dew_cutlass")
    unnamed = generation.gpu_target("sm86").replace(generation="sm87")
    assert generation.cutlass_build(unnamed) == wheel.architecture(8, 7) is not None


def cutlass_runs_a_mapped_projection_as_exactly_as_xla_where_chosen(shared):
    """`jax.vmap` over CUTLASS's launches: their FFI calls' sequential batching, each map one launch in turn
    (row 4389)."""
    here = generation.gpu_target().generation
    if generation.cutlass_build(generation.gpu_target()) is None:
        pytest.skip(f"no installed dew-cutlass holds kernels for {here}")
    group_sizes = np.asarray(SIZES["ragged"], np.int32)

    def draw(seed):
        first, second = (operands(SIZES["ragged"], jnp.bfloat16, seed + offset)[:3]
                         for offset in (0, 1 << 16))
        x, w, dy = (np.stack([np.asarray(a, jnp.bfloat16), np.asarray(b, jnp.bfloat16)])
                    for a, b in zip(first, second, strict=True))
        return x, w[0] if shared else w, dy

    def mapped(implementation, dtype=jnp.bfloat16):
        one = with_gradients(lambda x, w: expert_projection(x, w, jnp.asarray(group_sizes, jnp.int32), dtype,
                                                            implementation, None))
        return jax.vmap(one, in_axes=(0, None if shared else 0, 0))
    def through_cutlass(x, w, dy):
        with generation.chosen(grouped_matmul="cutlass"):
            return mapped("pallas")(x, w, dy)

    assert_as_exact(jax.jit(through_cutlass), jax.jit(mapped("xla")), draw,
                    f"cutlass mapped{' shared' if shared else ''}", seeds=SEEDS,
                    truth_fn=mapped("xla", jnp.float64))


def _dense_call(rows: int, depth: int, widths: tuple[int, ...]):
    """A dense bf16 product of `rows` by matrices of `widths` side by side (one, a single width), as `gemm`
    binds it on Mosaic GPU's launch: the launch and its bound call."""
    from dew.nn.kernels.gemm import _gemm_call

    x = jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16)
    grouped = tuple(jax.ShapeDtypeStruct((1, depth, width), jnp.bfloat16) for width in widths)
    call, product = _gemm_call(x, grouped[0], gemm_route.DENSE_SIZES, None, (), (), None, (), (),
                               (jnp.dtype(jnp.bfloat16),) * len(widths), several=len(widths) > 1,
                               transpose_rhs=False, interpret=False, precision=None, dense=True, paired=None,
                               first=None, gather=None, scatter=None, summed_as=(), beside=grouped[1:])
    launch, bound = grouped_matmul.grouped_case(*call, product=product, whole=True).call.bound[
        grouped_matmul.MosaicGmm.name]
    assert isinstance(launch, grouped_matmul.MosaicGmm)
    return launch, bound


def test_a_b300s_matrices_side_by_side_walk_their_emitted_widths():
    """`MosaicGmm._priced` of matrices side by side (`gemm`'s `beside`), each padded to its own whole column
    tiles as its launch emits them (`_aligned_extents`): a gated residual site's rank of 320 beside its 4-wide
    inject at one CTA's 128-column tile walks four column tiles a row tile (384 and 128 columns), a third
    more than their 324 columns concatenated walk (three), where the walk once priced them as three (row
    17769)."""
    tile = tiling.Tiles(128, 128, 64, 4, 1, family="tcgen05")
    with generation.assumed("sm103"):
        target = generation.gpu_target()
        calls = (_dense_call(32768, 8192, (320, 4)), _dense_call(32768, 8192, (324,)))
        beside, joined = (launch._priced(bound, tile, target) for launch, bound in calls)
    assert beside.output * 3 == joined.output * 4, (beside.output, joined.output)


def test_an_amperes_gpt_oss_forward_takes_a_half_swizzle_width_beside_its_odd_widths():
    """`derivation._derived_columns`: on gpt-oss's 2880-wide expert forward, 64 x 160 ran faster than the
    64 x 192 of the widest swizzle's widths and than 128 x 96; Qwen3-30B-A3B's 2048 keeps them."""
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    launch = grouped_matmul.MosaicGmm()
    target = generation.gpu_target("NVIDIA A100-SXM4-80GB")

    def derived(rows: int, experts: int, depth: int, width: int) -> tiling.Tiles:
        call = launch.bind(bf16((rows, depth)), bf16((experts, depth, width)),
                           jax.ShapeDtypeStruct((experts,), jnp.int32), interpret=False, out_dtype="bfloat16",
                           trans_rhs=False, dense=False)
        tile = launch.derived(call, target)
        assert tile is not None
        return tile

    with generation.assumed(target):
        odd, even = derived(32768, 32, 2880, 2880), derived(65536, 128, 768, 2048)
    assert odd.block_n % 32 == 0 and odd.block_n % 64, odd
    assert even.block_n % 64 == 0, even


def test_a_hoppers_kernel_gradient_takes_a_cooperative_tile_whole_or_its_depth_leaves_partial():
    """`MosaicTgmm._ragged`: a depth some count of consumers' rows divides keeps whole tiles (GPT-OSS's
    2880, fifteen of three consumers' 192), one no count divides (2752) a cooperative tile whose partial
    share's rows past the depth are stored nowhere (`mosaic_tgmm.ragged_rows`; row 2295: one consumer's 64 x
    192 tile ran behind Triton's). A 128-row tile's three 64-column atoms at 2880 split two and one, so the
    launch's own count, at the classes it states, is every place's over its walk (row 16238)."""
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((128,), jnp.int32)
    launch = grouped_matmul.MosaicTgmm()
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        bound = launch.bind(bf16((32768, 2880)), bf16((32768, 2880)), sizes, (), out_dtype="float32",
                            interpret=False)
        tile = launch.derived(bound, target)
        assert tile is not None and launch.legal(bound, tile, target)
        assert launch.candidate(bound, tile, target)
        assert tile.warpgroups > 1 and 2880 % tile.block_m == 0, tile
        cooperative = tiling.Tiles(128, 192, 64, 2, 1, warpgroups=2, family="wgmma")
        ragged = launch.bind(bf16((32768, 2752)), bf16((32768, 2880)), sizes, (), out_dtype="float32",
                             interpret=False)
        assert 2752 % cooperative.block_m and 2752 % 192 and launch.legal(ragged, cooperative, target) and (
            launch.candidate(ragged, cooperative, target))
        lowered = functools.partial(mosaic_tgmm.tgmm, tiles=cooperative, out_dtype=jnp.float32,
                                    multiprocessors=132, interpret=False)
        # Lowered for an H100 whatever the lane's GPU: Mosaic reads the architecture from the abstract
        # device (an A100's default rejected the H100's barrier copy).
        mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
        with jax.sharding.use_abstract_mesh(mesh):
            traced = jax.jit(lowered).trace(bf16((4096, 2880)), bf16((4096, 2880)),
                                            jax.ShapeDtypeStruct((16,), jnp.int32))
            traced.lower(lowering_platforms=("cuda",))
            # Its consumers' shares unequal, each counted at its own place.
            assert _counted_alike(traced, cooperative, mosaic_tgmm.tgmm_walked(
                cooperative, pricing.family_of(cooperative, jnp.bfloat16), rows=4096, m=2880, n=2880,
                groups=16, per=16, dense=False, whole_steps=False, unstaged=False, interpret=False)) is None
        whole = launch.derived(launch.bind(bf16((32768, 2048)), bf16((32768, 2880)), sizes, (),
                                           out_dtype="float32", interpret=False), target)
        assert whole is not None and 2048 % whole.block_m == 0, whole
    # The interpreted launches on this CPU whatever the lane's default device, as the interpreter runs them.
    with generation.assumed("sm90"), on_the_host():
        rng = np.random.default_rng(37)
        tokens = jnp.asarray(rng.integers(-3, 4, size=(300, 320)), jnp.bfloat16)
        cotangent = jnp.asarray(rng.integers(-3, 4, size=(300, 128)), jnp.bfloat16)
        groups = jnp.asarray([100, 0, 150, 30], jnp.int32)

        def gradient(block_m, warpgroups):
            tiles = tiling.Tiles(block_m, 128, 64, 2, 1, warpgroups=warpgroups, family="wgmma")
            return np.asarray(mosaic_tgmm.tgmm(tokens, cotangent, groups, tiles=tiles, out_dtype=jnp.float32,
                                              multiprocessors=4, interpret=grouped_launch.INTERPRETED))

        np.testing.assert_array_equal(gradient(128, 2), gradient(64, 1))
    with generation.assumed("sm80"), on_the_host():
        tokens = jnp.asarray(rng.integers(-3, 4, size=(300, 264)), jnp.bfloat16)
        cotangent = jnp.asarray(rng.integers(-3, 4, size=(300, 64)), jnp.bfloat16)
        narrow = tiling.Tiles(192, 64, 32, 2, 1, family="mma.sync")
        got = mosaic_tgmm.tgmm(tokens, cotangent, groups, tiles=narrow, out_dtype=jnp.float32,
                              multiprocessors=4, interpret=grouped_launch.INTERPRETED)
    # Every product and sum exact (small integers): each group's rows' tokens times their cotangent.
    ends = np.cumsum(np.asarray(groups))
    exact = np.stack([np.asarray(tokens, np.float64)[end - size:end].T @ np.asarray(cotangent, np.float64)[
        end - size:end] for end, size in zip(ends, np.asarray(groups), strict=True)])
    np.testing.assert_array_equal(np.asarray(got), exact)


def test_an_a100s_two_consumers_take_no_tile_whose_blocks_split_into_no_shares_of_their_copies():
    """`CpAsync.shares`, the rest refused by `mosaic_sm80._filled` (pinned at 128 x 192 x 32, it raised):
    [32, 192] splits into two shares of neither 32-row chunks nor 128-byte swizzled rows; 64-deep does."""
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    launch = grouped_matmul.MosaicGmm()
    with generation.assumed("sm80"):
        target = generation.gpu_target()
        sizes = jax.ShapeDtypeStruct((32,), jnp.int32)
        bound = launch.bind(bf16((32768, 2880)), bf16((32, 2880, 2880)), sizes, out_dtype="bfloat16",
                            trans_rhs=False, interpret=False)
        unshared = tiling.Tiles(128, 192, 32, 5, 1, warpgroups=2, family="mma.sync")
        assert not launch.candidate(bound, unshared, target)
        assert launch.candidate(bound, dataclasses.replace(unshared, block_k=64), target)


def test_a_paired_products_input_gradient_adds_its_parts_on_the_launch_its_plain_product_takes():
    """`gemm._added` (row 2164): the first product summed into the second's epilogue, rounded once;
    `_keeps_launch`: an H100's warpgroup MMA and an A100's mma.sync both count the hook."""
    rng = np.random.default_rng(41)
    tokens = jnp.asarray(rng.integers(-3, 4, size=(200, 128)), jnp.bfloat16)
    first, second = (jnp.asarray(rng.integers(-3, 4, size=(3, 128, 128)), jnp.bfloat16) for _ in range(2))
    cotangents = tuple(jnp.asarray(rng.integers(-3, 4, size=(200, 128)), jnp.bfloat16) for _ in range(2))
    sizes = jnp.asarray([70, 0, 120], jnp.int32)
    prior = jnp.zeros((200, 128), jnp.float32)
    options = {"interpret_on_cpu": True, "precision": None, "transpose_rhs": True, "dense": False,
               "first": None, "gather": None}
    def paired(tokens):
        return gemm.gemm(tokens, first, sizes, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16,) * 2,
                         paired=second, interpret_on_cpu=True)

    wide = sum(jax.lax.ragged_dot(d.astype(jnp.float32), jnp.swapaxes(m, 1, 2).astype(jnp.float32), sizes)
               for d, m in zip(cotangents, (first, second), strict=True))
    for generation_name in ("sm90", "sm80"):
        with generation.assumed(generation_name):
            assert gemm_route._keeps_launch(cotangents[1], second, sizes, gemm._added, (prior,),
                                            (jnp.bfloat16,), (jnp.bfloat16,), options,
                                            consumer=gemm_route.Consumer.PRIOR_ADD), generation_name
        # Interpreted on the host's CPU, whatever GPU it has (row 7130).
        with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
              jax.default_device(jax.devices("cpu")[0])):
            [d_tokens] = jax.vjp(paired, tokens)[1](cotangents)
        np.testing.assert_array_equal(np.asarray(d_tokens), np.asarray(wide.astype(jnp.bfloat16)),
                                      err_msg=generation_name)

    # A scatter makes both products gather the upstream rows. One wide
    # partial must survive across launches, but the second can add it directly
    # even where the hooked walk uses a different tile.
    shape = jax.ShapeDtypeStruct
    rows = shape((65536, 2048), jnp.bfloat16)
    bank = shape((256, 2048, 512), jnp.bfloat16)
    dy = shape((65536, 512), jnp.bfloat16)

    def pull(x, gate, up, counts, order, dg, du):
        def project(x):
            return gemm.gemm(x, gate, counts, scatter=order, paired=up, out_dtype=x.dtype,
                             out_dtypes=(x.dtype, x.dtype))

        return jax.vjp(project, x)[1]((dg, du))[0]

    with (generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"),
          jax.default_matmul_precision("tensorfloat32"), tuning.seen() as launches):
        result = jax.eval_shape(pull, rows, bank, bank, shape((256,), jnp.int32),
                                shape((65536,), jnp.int32), dy, dy)
    stores = [jnp.dtype(call.arguments.arguments["out_dtype"]) for call in launches
              if isinstance(call.op, grouped_matmul.MosaicGmm)
              and call.op._generated_extents(call.arguments)[-1] == rows.shape[1]]
    assert result.dtype == rows.dtype
    assert stores.count(jnp.dtype(jnp.float32)) == stores.count(rows.dtype) == 1


def test_a_gated_products_cotangent_is_stored_as_its_vjp_reads_it():
    """`gemm._input_cotangents`: a gated experts layer's down projection (a step's 196608 routed rows over 256
    experts of 2048 to 512, on an H100 and a B300) forms its gated product's cotangent in bf16, the dtype its
    VJP reads it in, whether that VJP is its epilogue or runs apart in XLA; fp32 stored, a layer wrote and
    read back 400 MB more to round it there."""
    for target in ("sm90", "sm103"):
        stored = [call["out_dtype"] for call in _down_input_gradients(target)]
        assert stored == ["bfloat16"], (target, stored)


GATED_EXPERTS = (196608, 2048, 512, 256)
"""A step's gated experts layer: 196608 routed rows over 256 experts of 2048 to 512."""


def _down_input_gradients(target: str) -> list:
    """A gated experts layer's down projection's input gradient launches on `target` (`GATED_EXPERTS`), as
    its loss's gradient makes them: each one's bound arguments."""
    rows, depth, width, experts = GATED_EXPERTS
    return [each.arguments.arguments for each in _gated_experts_launches(target)
            if isinstance(each.op, grouped_matmul.MosaicGmm)
            and each.arguments.arguments["tokens"].shape == (rows, depth)
            and each.arguments.arguments["kernel"].shape == (experts, width, depth)]


def _gated_experts_launches(target: str, extents: tuple[int, int, int, int] = GATED_EXPERTS) -> list:
    """Every launch a gated experts layer's loss and its gradient make on `target` (of `extents`, rows, depth,
    width and experts: `GATED_EXPERTS`)."""
    with generation.assumed(target), tuning.seen() as launched:
        _gated_experts_traced(extents)
    return list(launched)


def _gated_experts_traced(extents: tuple[int, int, int, int] = GATED_EXPERTS) -> None:
    """A gated experts layer's loss and its gradient traced abstractly (of `extents`, rows, depth, width and
    experts), as a step's makes them, on the target in scope."""
    from dew.nn import moe

    rows, depth, width, experts = extents
    sizes = jnp.full((experts,), rows // experts, jnp.int32)

    def loss(x, gate, up, down):
        out = moe.gated_experts(x, gate, up, down, sizes, jnp.bfloat16, "auto", None, "swiglu", None)
        return jnp.sum(out.astype(jnp.float32))

    shapes = (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
              *(jax.ShapeDtypeStruct((experts, depth, width), jnp.bfloat16),) * 2,
              jax.ShapeDtypeStruct((experts, width, depth), jnp.bfloat16))
    jax.eval_shape(jax.grad(loss, argnums=(0, 1, 2, 3)), *shapes)


@pytest.mark.parametrize(("target", "fused"), [("sm90", False), ("sm100", True), ("sm103", True)])
def test_a_gated_experts_layers_gated_product_pulls_back_where_its_down_projections_read_out_holds_it(target,
                                                                                                    fused):
    """Row 16796: a step's gated experts layer (`GATED_EXPERTS`: 196608 routed rows over 256 experts of 2048
    to 512) on an H100, a B200 and a B300. Its down projection's input gradient takes the gated product's
    pullback as its epilogue (`gemm._prologue_pulled`) where its register model holds the hook's live set at
    the read-out it narrows to (`grouped_mosaic._Mosaic._read_out`): a B200's and a B300's pair, read out
    narrower than its four chunks, whose CTA spilled 224 to 308 bytes holding five to seven live tiles of
    each (`test_gemm_tcgen05`'s gated pullback compiles: none spilled); an H100's 128 x 128 tile, its sides
    staged whole beside its walk, leaves it, and its rows' launch takes it (`pulled.PULLED`: each element's
    cotangents from its own tiles, read and written once), not XLA's fusion, which a B200 ran at a third of
    its bandwidth (605 of 973 us). A block naming the pullback (its rows' launch or XLA's) runs it apart as
    named on all three, the fused epilogue set aside."""
    pulled = [call["hooks"].epilogue is not None for call in _down_input_gradients(target)]
    assert pulled == [fused], pulled
    taken = {}
    for named in ("pallas", "xla"):
        with generation.assumed(target), generation.chosen(prologue_pullback=named), \
                generation.routes() as routes:
            _gated_experts_traced()
        taken[named] = [each.kernel for each in routes if each.choice is generation.Choice.PROLOGUE_PULLBACK]
    assert taken == {"pallas": ["pallas"], "xla": ["xla"]}, taken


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


@pytest.mark.parametrize(("tokens", "sizes"), [(64, COMBINED_SIZES), (8, (5, 6, 5))],
                         ids=["128 slots", "16 slots"])
def test_a_combined_down_projections_reverse_runs_as_its_input_gradients_epilogue(tokens, sizes):
    """A mixture's down projection of a gated product its prologue (`activations.gated_hook`, the up its
    side), its rows weighed and summed into their tokens (`combined.Combined`), its groups starting mid-tile,
    differentiated: its input gradient's epilogue (`gemm_route.combined_pulled`, `hooks.PulledCombined`)
    pulls each slot's row back through its weight and the prologue, weighs the kernel gradient's rows and
    sums each weight's partials over blocks of a chunk's columns, a row's stored by its own group's walk
    (`stores.staged`), so no `[slots, hidden]` wide product is stored: the gate's, the up's and the
    matrices' gradients bitwise those of the pullback run apart (a block naming the prologue's pullback,
    `gemm._prologue_cotangents`), the weights' within two fp32 reductions of theirs. An sm90's launch, over
    128 slots and over a small batch's 16, fewer than a share's rows, its shares' rows within them stored by
    the warpgroup's threads (`stores.clipped_rows`), the launch taken all the same. (An sm80's launches read
    and write no rows through a table, so its combined products and their reverse run apart.)"""
    from reference_error import assert_fp32_reduction_bound

    from dew.nn.activations import gated_hook

    order, table, gate, up, down, weights, cotangent = _combined_down(16796, tokens)
    loss = _combined_loss(order, table, cotangent, sizes)

    with generation.assumed("sm90", interpreted=True):
        with tuning.seen() as launches:
            fused = jax.grad(loss, argnums=(0, 1, 2, 3))(gate, up, down, weights)
        with generation.chosen(prologue_pullback="xla"):
            apart = jax.grad(loss, argnums=(0, 1, 2, 3))(gate, up, down, weights)
    summed = [each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm) and any(
        getattr(form, "summed", False) for form in each.arguments.arguments["hooks"].out_forms or ())]
    assert summed, launches
    for ours, theirs in zip(fused[:3], apart[:3], strict=True):
        np.testing.assert_array_equal(np.asarray(ours, np.float32), np.asarray(theirs, np.float32))
    # Each route's weight's terms: its slot's row of the input gradient's product against the gated product.
    experts = np.repeat(np.arange(down.shape[0]), sizes)
    rows = np.asarray(cotangent.astype(jnp.bfloat16), np.float64)[np.asarray(order) // table.shape[1]]
    product = np.einsum("rw,rhw->rh", rows, np.asarray(down, np.float64)[experts])
    hidden = np.asarray(gated_hook("swiglu")(gate, up), np.float64)
    magnitudes = np.sum(np.abs(product * hidden), axis=-1)[np.asarray(table)]
    assert_fp32_reduction_bound(fused[3], apart[3], magnitudes, terms=gate.shape[1])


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


def test_a_gated_experts_layers_hooks_hold_as_keys_and_travel_to_a_worker():
    """A gated experts layer's grouped launches on a B300, forward and gradient, state their hooks as values
    (`activations.gated_hook` and `rounded_gated`, `gemm._prologue_pulled`'s `PulledPrologue`,
    `derivatives.bound_span`): each holds as a lowering's key (`tuning.holdable`, so a layer's launch is
    traced and counted once) and pickles (a `dew-certify` worker process takes it). The three were closures,
    which every layer traced and counted again on the main thread, none shipping to a worker. Its experts 64
    wide, its down projection's input gradient's tile one read-out chunk, whose registers hold its pullback
    (`pricing.READ_OUTS_HELD`)."""
    import pickle

    rows, depth, _, experts = GATED_EXPERTS
    launches = _gated_experts_launches("sm103", (rows, depth, 64, experts))
    stated = [each.arguments.arguments["hooks"] for each in launches
              if isinstance(each.op, grouped_matmul.MosaicGmm)]
    hooks = [hook for held in stated for hook in (held.prologue, held.epilogue) if hook is not None]
    assert len(hooks) >= 2, hooks
    for hook in hooks:
        assert tuning.holdable(hook), hook
        pickle.dumps(hook)


UNSEEN = {
    "ampere-class": targets.GpuTarget("sm80", "Unmeasured Ampere-class GPU", shared_limit=99 * 1024,
                                         multiprocessors=46, clock_hz=1.4e9, memory_bandwidth=0.45e12,
                                         host_links={}),
    "hopper-class": targets.GpuTarget("sm90", "Unmeasured Hopper-class GPU", shared_limit=180 * 1024,
                                         multiprocessors=78, clock_hz=1.6e9, memory_bandwidth=2.4e12,
                                         host_links={}),
}
"""GPUs no row measured, unlike the measured parts: fewer multiprocessors than an A100 with an sm86's
smaller block; fewer multiprocessors, a smaller block and another L2 bandwidth than an H100."""


@INTERPRETS
def test_a_tile_of_192_columns_stages_every_column_it_writes():
    """A consumer stages its bf16 output in chunks of at most 128 columns that divide its tile: a 192-column
    tile, one warpgroup or two, writes all of its columns, each a value its exact products admit. A dense
    forward at 128 x 160 (a matrix block's rows 320 bytes as it lies, no whole number of the widest swizzle's
    128) stages its matrix's columns in parts (`allocations.parts_staged`: 128 and 32), a product and an
    accumulator a part, bitwise the plain product and lowered for a GH200; and a 160-wide pin of a GH200's
    2560-wide forward completes to the staging its parts take, legal."""
    sizes = SIZES["ragged"]
    x, w, _, group = operands(sizes, jnp.bfloat16)
    wide = np.tile(w, (1, 1, 2))[..., :192]
    forward = ends(forward_products(x[:sum(sizes)], wide, sizes), BFLOAT16)
    for warpgroups in (1, 2):
        tiles = tiling.Tiles(128, 192, 64, 2, 1, warpgroups=warpgroups, family='wgmma')
        got = mosaic_gpu.gmm(jnp.asarray(x, jnp.bfloat16), jnp.asarray(wide, jnp.bfloat16),
                             jnp.asarray(sizes, jnp.int32), tiles=tiles, transpose_rhs=False,
                             out_dtype=jnp.bfloat16, multiprocessors=1, interpret=grouped_launch.INTERPRETED)
        routed(got, group, forward, f"forward {tiles}")
    draw = np.random.default_rng(15790)
    rows, matrix = (jnp.asarray(draw.integers(-3, 4, shape), jnp.bfloat16)
                    for shape in ((256, 128), (1, 128, 320)))
    tiles = tiling.Tiles(128, 160, 64, 2, 1, warpgroups=2, family="wgmma", staging=(32, 2))
    run = functools.partial(mosaic_gpu.gmm, group_sizes=jnp.asarray([256], jnp.int32), tiles=tiles,
                            transpose_rhs=False, out_dtype=jnp.float32, multiprocessors=4, dense=True)
    with generation.assumed("sm90"):
        assert allocations.parts_staged(pricing.family_of(tiles, jnp.bfloat16), tiles, jnp.bfloat16,
                                        plain=True) == (128, 32)
        parted = run(rows, matrix, interpret=grouped_launch.INTERPRETED)
    plain = np.asarray(rows, np.float32) @ np.asarray(matrix[0], np.float32)
    np.testing.assert_array_equal(np.asarray(parted), plain)
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(functools.partial(run, interpret=False)).trace(bf16((256, 128)), bf16((1, 128, 320))).lower(
            lowering_platforms=("cuda",))
    launch, target = grouped_matmul.MosaicGmm(), generation.gpu_target("NVIDIA GH200 480GB")
    with generation.assumed(target):
        down = launch.bind(bf16((12288, 9216)), bf16((1, 9216, 2560)), jax.ShapeDtypeStruct((1,), jnp.int32),
                           out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True)
        narrowed = dataclasses.replace(launch.derived(down, target), block_n=160, staging=None)
        pinned = launch.completed(down, narrowed)
        assert allocations.parts_staged(pricing.family_of(pinned, jnp.bfloat16, target), pinned, jnp.bfloat16,
                                        plain=True) is not None, pinned
        assert launch.legal(down, pinned, target), pinned


HERE = here()


def ampere(generation_name: str = "sm80"):
    """The assumed device an mma.sync test runs on: the process's own Ampere-class GPU, else
    `generation_name`'s, which a CPU interprets."""
    return generation.assumed(generation_name if HERE == "cpu" else None)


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


@pytest.mark.parametrize(("name", "layered", "scattered"),
                         [("sm90", False, True), ("sm90", True, False), ("sm100", True, True)],
                         ids=["h100-scattered", "h100-stack-layer", "b200-stack-layer-scattered"])
def test_a_gathered_projections_reverse_pass_reads_its_rows_where_they_lie(scattered, name, layered):
    """`a_gathered_projection_is_its_gathered_rows_projection`: on an H100 the kernel and input gradients
    read through the tables, none gathered first (row 1376); `layered`, layer read in place (row 5391),
    the pair one launch on an H100, two on a B200; `scattered`, rows written through the permutation."""
    rng = np.random.default_rng(5)
    # 64 deep and wide, one step and one column tile a launch: every path the cell names at a quarter of
    # the interpreter's work at 128 (row 8942: past its group's target).
    tokens = jnp.asarray(rng.integers(-3, 4, size=(40, 64)), jnp.bfloat16)
    stacked = (3,) if layered else ()
    matrices = jnp.asarray(rng.integers(-3, 4, size=(2, *stacked, 3, 64, 64)), jnp.bfloat16)
    layer = jnp.asarray(2, jnp.int32) if layered else None
    # Interpreted on the host's CPU, whatever GPU it has: a B200's kernels compiled for a GH200 abort its
    # process (row 7130).
    with (generation.assumed(name), generation.chosen(grouped_matmul="mosaic"),
          jax.default_device(jax.devices("cpu")[0])):
        a_gathered_projection_is_its_gathered_rows_projection(tokens, matrices, rng, scattered=scattered,
                                                              interpret_on_cpu=True, layer=layer)


def a_gathered_projection_is_its_gathered_rows_projection(tokens, matrices, rng, *, scattered: bool,
                                                          interpret_on_cpu: bool = False, layer=None):
    """`gemm.gemm`'s `gather`; `scattered`, cotangents read back through the permutation (row 12396);
    an unpaired epilogue's named rounding read back where its rows landed (row 7131)."""
    table = jnp.asarray(rng.integers(0, 30, 72), jnp.int32)
    slots = jnp.asarray(rng.permutation(72), jnp.int32) if scattered else None
    sizes = jnp.asarray([20, 0, 44], jnp.int32)
    options = {"out_dtype": tokens.dtype, "out_dtypes": (tokens.dtype,) * 2,
               "interpret_on_cpu": interpret_on_cpu}

    def fused(tokens, first, second):
        return gemm.gemm(tokens, first, sizes, paired=second, gather=table, scatter=slots, layer=layer,
                         **options)

    def apart(tokens, first, second):
        first, second = (first, second) if layer is None else (first[layer], second[layer])
        outs = gemm.gemm(tokens[table], first, sizes, paired=second, **options)
        return outs if slots is None else tuple(jnp.zeros_like(out).at[slots].set(out) for out in outs)

    operands = (tokens, matrices[0], matrices[1])
    tangents = tuple(jnp.asarray(rng.integers(-2, 3, size=operand.shape), operand.dtype)
                     for operand in operands)
    cotangent = tuple(jnp.asarray(rng.integers(-2, 3, size=(72, matrices.shape[-1])), tokens.dtype)
                      for _ in range(2))
    def checked(f):
        # One program a route, its value, its tangent and its reverse pass: run op by op, each derivative's
        # launches traced and their operations compiled apart, most of the case's time.
        def run(operands, tangents, cotangent):
            return (*jax.jvp(f, operands, tangents), jax.vjp(f, *operands)[1](cotangent))
        return jax.jit(run)(operands, tangents, cotangent)

    (*forward, pulled), (*forward_apart, pulled_apart) = checked(fused), checked(apart)
    jax.tree.map(np.testing.assert_array_equal, forward, forward_apart)
    jax.tree.map(np.testing.assert_array_equal, pulled[1:], pulled_apart[1:])
    # fp32 tokens: each route's cotangent as wide as its sum, so the rows gathered first's, bitwise.
    # Narrow ones: each slot's products with both matrices, every route of a token summed exactly
    # (integers: float64 holds each sum) and rounded once to the tokens' dtype (row 12396), where the rows
    # gathered first round each route's before they add.
    wide = jnp.dtype(tokens.dtype).itemsize >= 4
    read = [np.asarray(c, np.float64) if slots is None else np.asarray(c, np.float64)[np.asarray(slots)]
            for c in cotangent]
    layered = [np.asarray(m, np.float64) if layer is None else np.asarray(m, np.float64)[int(layer)]
               for m in matrices]
    groups = np.repeat(np.arange(3), np.asarray(sizes))
    routes = np.zeros((72, tokens.shape[1]))
    for slot, group in enumerate(groups):
        routes[slot] = sum(c[slot] @ m[group].T for c, m in zip(read, layered, strict=True))
    want = np.zeros(tokens.shape)
    np.add.at(want, np.asarray(table), routes)
    np.testing.assert_array_equal(np.asarray(pulled[0]), np.asarray(pulled_apart[0]) if wide
                                  else np.asarray(jnp.asarray(want, tokens.dtype)))

    def squared(acc):  # the accumulator read through its rounding alone, the named second output
        rounded = acc.astype(tokens.dtype)
        return rounded * rounded, rounded

    named = {**options, "epilogue": Hook(squared), "named": (None, "rounded")}

    def named_fused(tokens, first):
        return gemm.gemm(tokens, first, sizes, gather=table, scatter=slots, layer=layer, **named)

    def named_apart(tokens, first):
        outs = gemm.gemm(tokens[table], first if layer is None else first[layer], sizes, **named)
        return outs if slots is None else tuple(jnp.zeros_like(out).at[slots].set(out) for out in outs)

    # Its matrix's gradient bitwise the rows gathered first's, and its tokens' theirs gathered wide (each
    # route's cotangent unrounded, summed in fp32, rounded once to the tokens' dtype: row 12396).
    def pulled_by(f, *operands):
        return jax.jit(lambda operands: jax.vjp(f, *operands)[1](cotangent))(operands)

    named_pulled, named_pulled_apart = (pulled_by(f, *operands[:2]) for f in (named_fused, named_apart))
    with generation.chosen(grouped_matmul="xla"):  # fp32 rows: XLA's product, the law's
        (widened,) = pulled_by(lambda rows: named_apart(rows, operands[1]), operands[0].astype(jnp.float32))
    np.testing.assert_array_equal(np.asarray(named_pulled[1]), np.asarray(named_pulled_apart[1]))
    np.testing.assert_array_equal(np.asarray(named_pulled[0]), np.asarray(widened.astype(operands[0].dtype)))


@INTERPRETS
def test_mma_sync_grouped_gemm_suppresses_ragged_rows_via_bounded():
    """`family.bounded`, `_row_bound`: one-consumer tiles (`tiles.sharing == 1`) bound each MMA's rows
    by its group's end, unaligned and empty groups included (rows 5623, 7091). A TF32 kernel gradient's
    neighbouring groups' rows (`boundaries.zero_neighbours_of`) zeroed in a 16-row step's 128-byte swizzled
    fp32 stage compile for an A100, written as mma.sync writes its accumulator's layout."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    tile_128 = tiling.Tiles(128, 128, 32, 3, 1, warpgroups=1, family="mma.sync")
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)

    def dew_fn(x, w, sizes):
        with (generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic"),
              tuning.pinned({grouped_matmul.MosaicGmm: tile_128})):
            return gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16, interpret_on_cpu=True)

    def ref_fn(x, w, sizes, *, dtype=jnp.float32):
        return jax.lax.ragged_dot(x.astype(dtype), w.astype(dtype), sizes,
                                  preferred_element_type=dtype).astype(
            jnp.float64 if dtype == jnp.float64 else jnp.bfloat16)

    for tag, counts in (("[64, 64]", (64, 64)), ("[48, 0, 35, 45]", (48, 0, 35, 45))):
        def draw(seed, counts=counts):
            rng = np.random.default_rng(7091 + len(counts) * 100 + seed)
            x = jnp.asarray(rng.standard_normal((128, 64)) / np.sqrt(64), jnp.bfloat16)
            w = jnp.asarray(rng.standard_normal((len(counts), 64, 128)) / np.sqrt(64), jnp.bfloat16)
            return x, w, jnp.asarray(counts, jnp.int32)

        assert_as_exact(jax.jit(dew_fn), jax.jit(ref_fn), draw, f"sm80 bounded {tag}", seeds=8,
                        truth_fn=functools.partial(ref_fn, dtype=jnp.float64))

    if generation.compile_only_gpus("sm80"):
        s_spec = jax.ShapeDtypeStruct((3,), jnp.int32)

        def compiled(x, w, s):
            with generation.chosen(grouped_matmul="mosaic"), tuning.pinned(
                    {grouped_matmul.MosaicGmm: tile_128}):
                return gemm.gemm(x, w, s, out_dtype=jnp.bfloat16)

        def kernel_gradient(x, dy):
            # The 40 GB SKU's own rates, the A100 the failure ran on, where the trace derives its tile.
            with (generation.assumed(generation.gpu_target("NVIDIA A100-SXM4-40GB")),
                  generation.chosen(grouped_matmul="mosaic")):
                return gemm.gemm_t(x, dy, jnp.asarray([12288], jnp.int32), out_dtype=jnp.float32,
                                   precision=jax.lax.Precision.DEFAULT)

        f32 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)
        with generation.assumed("sm80"):
            records = compile_mosaic_kernels(
                [KernelCase("sm80_row_idle_grouped",
                            lambda: (compiled, (bf16((192, 64)), bf16((3, 64, 128)), s_spec))),
                 KernelCase("sm80_tf32_kernel_gradient",
                            lambda: (kernel_gradient, (f32((12288, 2560)), f32((12288, 9216)))))], "sm80")
        assert not (failed := mosaic_failures(records)), "\n".join(failed)


def test_an_amperes_transposed_walk_prefetches_where_its_panels_hold_in_l2():
    """`CpAsync` only where operand panels take at most half an L2 partition (`pricing.prefetch_held`):
    an A100's input gradients ran faster to 10,240 deep, slower from 24,576, its kernel gradients
    faster at 8192 rows (row 14427); forward prefetch registers at 32-deep steps (row 5271)."""
    launch, gradient = grouped_matmul.MosaicGmm(), grouped_matmul.MosaicTgmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    one = jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed("sm80"):
        target = generation.gpu_target()
        tile = tiling.Tiles(128, 128, 32, 3, 1, warpgroups=1, family="mma.sync")
        family = pricing.family_of(tile, jnp.bfloat16, target)
        assert pricing.prefetch_held(tile, 10240, jnp.bfloat16, target)
        assert not pricing.prefetch_held(tile, 24576, jnp.bfloat16, target)

        def regs(depth, *, transposed):
            ba = launch.bind(bf16((1024, depth)), bf16((1, 1024, depth) if transposed else (1, depth, 1024)),
                             one, out_dtype="bfloat16", trans_rhs=transposed, interpret=False, dense=True)
            return pricing.prefetch_registers(family, tile, ba=ba, target=target)

        assert (regs(10240, transposed=False), regs(24576, transposed=False)) == (16, 16)
        assert (regs(10240, transposed=True), regs(24576, transposed=True)) == (16, 0)

        def kernel_gradient(*, interpret):
            return gradient.bind(bf16((8192, 4096)), bf16((8192, 1024)), one, out_dtype="bfloat16",
                                 interpret=interpret, dense=True)

        def input_gradient(*, interpret):
            return launch.bind(bf16((1024, 10240)), bf16((1, 1024, 10240)), one, out_dtype="bfloat16",
                               trans_rhs=True, interpret=interpret, dense=True)

        compiled, interpreted = kernel_gradient(interpret=False), kernel_gradient(interpret=True)
        assert pricing.tgmm_prefetch_registers(family, tile, ba=compiled, target=target) == 16
        assert pricing.tgmm_prefetch_registers(family, tile, ba=interpreted, target=target) == 0
        # The launches' own register counts hold them (a compiled call's beyond an interpreted one's).
        assert (gradient.registers(compiled, tile, target)
                == gradient.registers(interpreted, tile, target) + 16)
        assert (launch.registers(input_gradient(interpret=False), tile, target)
                == launch.registers(input_gradient(interpret=True), tile, target) + 16)
        # A split kernel gradient's runs (`mosaic_tgmm._tgmm_split`) walk whole steps no dense call states.
        split = dataclasses.replace(tile, splits=2)
        assert pricing.tgmm_prefetch_registers(family, split, ba=compiled, target=target) == 0
