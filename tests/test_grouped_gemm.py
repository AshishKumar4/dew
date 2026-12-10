"""The grouped GEMM template's kernels and their choice: Dew's Mosaic GPU grouped matmuls for Hopper
(`dew.nn.kernels.templates.gemm.mosaic_gpu`), interpreted on the CPU, each output element held to its
exact products (check 2's native GEMM contract, tests/native_certificates.py); the MoE dispatcher's
implementations; and the cost model (`dew.nn.kernels.templates.cost`) on analytic launches."""


import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from certified import lane
from generation_support import INTERPRETS, here, lowers, on_the_host
from jax.sharding import Mesh
from native_certificates import forward_products, kernel_gradient_products, native_dot_ends
from op_certificates import BFLOAT16, FLOAT16, FLOAT32
from reference_error import assert_as_exact, equations, with_gradients

from dew.nn.kernels import (
    gemm,
    gemm_route,
    generation,
    grouped_cutlass,
    grouped_launch,
    grouped_matmul,
    grouped_triton,
    targets,
    tuning,
)
from dew.nn.kernels.templates.gemm import mosaic_gpu, mosaic_tgmm, tiling
from dew.nn.kernels.templates.hooks import Hook, Side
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


def operands(sizes, dtype, seed=0):
    """Rows (`ROWS`, or the groups' where they are more), per-group matrices and a cotangent, rounded to
    `dtype`, and the group of each row (-1 past the routed ones)."""
    rng = np.random.default_rng(seed)
    rows = max(ROWS, sum(sizes))
    x = rounded(rng.normal(size=(rows, DEPTH)), dtype)
    w = rounded(rng.normal(size=(len(sizes), DEPTH, WIDTH)) / np.sqrt(DEPTH), dtype)
    dy = rounded(rng.normal(size=(rows, WIDTH)), dtype)
    group = np.full(rows, -1)
    group[:sum(sizes)] = np.repeat(np.arange(len(sizes)), sizes)
    return x, w, dy, group


@INTERPRETS
@pytest.mark.parametrize("sizes", list(SIZES), ids=list(SIZES))
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_the_hopper_grouped_matmuls_sum_each_groups_rows_as_exactly_as_xla(sizes, dtype):
    """Both orientations of the forward, and the kernel gradient, interpreted on a CPU, at row blocks
    groups share and blocks of their own: every element a value its exact products admit summed in fp32
    and rounded once (check 2's native GEMM contract, per element, so one draw holds every element),
    unrouted rows and empty groups exactly zero."""
    # Each tile once a cell, in one orientation, and half the kernel gradient's tiles, by turns over the
    # dtypes and groupings: every pair of a dtype, a grouping, a tile and an orientation meets in some cell
    # (a covering of their pairs), half the kernels their product ran.
    turn = (list(SIZES).index(sizes) + (dtype == jnp.float16)) % 2
    sizes = SIZES[sizes]
    x, w, dy, group = operands(sizes, dtype)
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


@lowers("sm90")
@pytest.mark.parametrize("launch,trans_rhs", [(grouped_matmul.MosaicGmm(), False),
                                              (grouped_matmul.MosaicGmm(), True),
                                              (grouped_matmul.MosaicTgmm(), None)],
                         ids=["MosaicGmm", "MosaicGmm-transposed", "MosaicTgmm"])
def test_the_hopper_grouped_matmuls_lower_for_an_h100_at_their_tile_and_a_narrow_pin(launch, trans_rhs):
    """The tile each Mosaic GPU launch derives at an expert layer's shapes (`Template.derived`), and the
    narrowest cooperative tile a pin may name there, of another block shape and schedule, lower for an
    H100 on the CPU, as a GPU session's compile would, over rows no multiple of 8; the forward's on a pair
    of multiprocessors and on one (its matrix's blocks multicast between the pair). The interpreter takes
    kernels Mosaic GPU's layout inference and TMA descriptors refuse; the GPU's tile gate runs each one
    (test_moe_precision)."""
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
        for config in {derived, narrow, paired}:
            jax.jit(functools.partial(launch.replace(config=config), **options)).trace(*args).lower(
                lowering_platforms=("cuda",))


def test_a_gh200_sums_exactly_only_the_grouped_forms_its_ab_qualified():
    """A GH200's launch sums a bf16 call's fp32 output exactly where its exactly summed walk prices no slower
    (row 15359), on the forms its paired A/B qualified alone (a grouped call's one product into one
    output). At that A/B's cell (six groups of 0, 70, 1, 129, 100 and 0 rows, 128 deep into 128 columns),
    traced on this CPU, its plain call sums exactly, and the same call paired with a second matrix or beside
    one sums as its tensor cores do: their walks, priced for the first output alone, were never qualified
    (row 15493)."""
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
    """A dense float16 product through Dew's selector's portable arm (`gemm.gemm`, `grouped_matmul` chosen
    `xla`, on this CPU) stating an explicit dot algorithm multiplies by it, as XLA's own dot does, where a
    precision level on 16-bit operands is the default product's: one XLA:CPU lacks (`F16_F16_F16`, its
    float16 accumulator) is refused as XLA's own dot refuses it, not run as the default product, and
    one it has (`BF16_BF16_F32` on bfloat16 operands) is XLA's own dot with it."""
    preset = jax.lax.DotAlgorithmPreset

    def through_dew(x, w, algorithm, out_dtype):
        with generation.chosen(grouped_matmul="xla"):
            return gemm.gemm(x, w, out_dtype=out_dtype, precision=algorithm)

    def xla_own(x, w, algorithm, out_dtype):
        return jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), precision=algorithm,
                                   preferred_element_type=out_dtype)

    # On this CPU whatever the lane's default device: a GPU's dot has the float16 accumulator XLA:CPU lacks.
    with on_the_host():
        x, w = jnp.asarray([[2048.0] + [1.0] * 6 + [-2048.0]], jnp.float16), jnp.ones((8, 1), jnp.float16)
        refusals = []
        for arm in (xla_own, through_dew):
            with pytest.raises(jax.errors.JaxRuntimeError) as refused:
                jax.block_until_ready(jax.jit(arm, static_argnums=(2, 3))(x, w, preset.F16_F16_F16,
                                                                          jnp.float16))
            refusals.append(str(refused.value).splitlines()[0])
        assert refusals[0] == refusals[1]
        rng = np.random.default_rng(0)
        xb, wb = (jnp.asarray(rng.normal(size=shape), jnp.bfloat16) for shape in ((4, 64), (64, 8)))
        def run(arm):
            return np.asarray(jax.jit(arm, static_argnums=(2, 3))(xb, wb, preset.BF16_BF16_F32, jnp.float32))

        np.testing.assert_array_equal(run(through_dew), run(xla_own))


def cutlass_runs_the_projection_as_exactly_as_xla_where_chosen(sizes, stacked=False, prologued=False):
    """Where the installed dew-cutlass holds this GPU's kernels, the projection's forward and both
    gradients through CUTLASS's launches, chosen by name and the forward's kernel pinned, are as exact as
    XLA's ragged dot from float64, unrouted rows and empty groups included. `stacked`, its matrices the
    second layer of a stack the call reads from its layer's first (a scanned stack's, `gemm._grouped`),
    which a pinned CUTLASS launch takes as a slice of the stack (row 4074). `prologued`, its rows
    scaled by a side of one value a row, `[rows, 1]` (an input-scaled MoE's routing weights), which a
    CUTLASS launch forms in XLA before its call (`grouped_cutlass._formed`), its gradient compared too."""
    # The wheel is optional: a process without it, or whose wheel holds no kernel for its GPU, runs the
    # template's launches, which the suite checks apart.
    here = generation.gpu_target().generation
    if generation.cutlass_built().get(here) is None:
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
    built = generation.cutlass_built().get(here)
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
    """On this GPU the template's grouped product of bfloat16 rows and matrices into an fp32 output (its
    route named, `mosaic_gpu`), forward and both gradients, is as exact as XLA's ragged dot from float64 at a
    `depth`-deep contraction: at the default precision its sums the tensor cores' own, as XLA's (cuBLAS's)
    are, which held a dense kernel gradient at cuBLAS's error from float64 on an A100 and an
    H100 at depths of 128 to 2048 (row 4331)."""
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
    """On this GPU the template named (`mosaic_gpu`) for a projection 2880 wide, gpt-oss-120b's (every tile
    width dividing it an odd multiple of 64), its groups' rows odd, so each group's last tile stores a
    one-row rung (an A100's in a row's layout, `swizzling.copied`: row 4474): its forward and both gradients
    are as exact as XLA's ragged dot, from float64."""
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


def cutlass_runs_a_mapped_projection_as_exactly_as_xla_where_chosen(shared):
    """Where the installed dew-cutlass holds this GPU's kernels, a projection mapped over a batch of two
    (`jax.vmap`: each its rows and cotangent, and its matrices unless `shared`), its forward and both
    gradients through CUTLASS's launches chosen by name, each map one launch in turn (their FFI calls'
    sequential batching, row 4389), are as exact as XLA's ragged dot mapped, from float64."""
    here = generation.gpu_target().generation
    if generation.cutlass_built().get(here) is None:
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


@pytest.mark.parametrize("generation_name", ["sm90", "sm100"])
def test_tritons_tile_counts_every_stage_where_its_mma_reads_shared_memory_asynchronously(generation_name):
    """Pallas Triton's pipeline holds all its stages where the MMA reads shared memory asynchronously
    (Hopper's wgmma, Blackwell's tcgen05), so the dense fp32 product of the exact-sums cell (64 rows, depth
    4096, 128 columns, at the highest precision) derives a tile whose `stages` steps fit the device's shared
    memory: a B200 refused the tile counted at `stages - 1` (row 4449)."""
    launch = grouped_triton.Gmm()
    f32 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        ba = launch.bind(f32((64, 4096)), f32((1, 4096, 128)), jax.ShapeDtypeStruct((1,), jnp.int32),
                         out_dtype="float32", trans_rhs=False, interpret=False, dense=True, exact_sums=True)
        tile = launch.derived(ba, target)
        assert tile is not None
        step = launch.loaded(tile) * 4
        assert launch.staged_bytes(ba, tile, target) >= tile.stages * step
        assert tile.stages * step <= targets.shared_budget(target)


@INTERPRETS
def test_a_hopper_forward_wider_than_its_swizzle_stages_its_matrix_in_parts():
    """A dense forward on an H100's bundle at 128 x 160 (a matrix block's rows 320 bytes as it lies `[depth,
    width]`, no whole number of the widest swizzle's 128) stages its matrix's columns in parts
    (`allocations.parts_staged`: 128 at the widest swizzle, 32 at their own), a product and an accumulator
    a part, each stored at its own columns: interpreted over small integers, its two column tiles bitwise
    the plain product, and lowered for a GH200; and the launch completes a 160-wide pin of a GH200's
    2560-wide forward to the staging its parts take, the pin legal."""
    from dew.nn.kernels.templates.gemm import allocations, pricing

    draw = np.random.default_rng(15790)
    x = jnp.asarray(draw.integers(-3, 4, (256, 128)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (1, 128, 320)), jnp.bfloat16)
    tiles = tiling.Tiles(128, 160, 64, 2, 1, warpgroups=2, family="wgmma", staging=(32, 2))
    run = functools.partial(mosaic_gpu.gmm, group_sizes=jnp.asarray([256], jnp.int32), tiles=tiles,
                            transpose_rhs=False, out_dtype=jnp.float32, multiprocessors=4, dense=True)
    with generation.assumed("sm90"):
        family = pricing.family_of(tiles, jnp.bfloat16)
        assert allocations.parts_staged(family, tiles, jnp.bfloat16, plain=True) == (128, 32)
        y = run(x, w, interpret=grouped_launch.INTERPRETED)
    np.testing.assert_array_equal(np.asarray(y), np.asarray(x, np.float32) @ np.asarray(w[0], np.float32))
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(functools.partial(run, interpret=False)).trace(bf16((256, 128)), bf16((1, 128, 320))).lower(
            lowering_platforms=("cuda",))
    launch, target = grouped_matmul.MosaicGmm(), generation.gpu_target("NVIDIA GH200 480GB")
    with generation.assumed(target):
        down = launch.bind(bf16((12288, 9216)), bf16((1, 9216, 2560)), jax.ShapeDtypeStruct((1,), jnp.int32),
                           out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True)
        derived = launch.derived(down, target)
        assert derived is not None
        pinned = launch.completed(down, dataclasses.replace(derived, block_n=160, staging=None))
        family = pricing.family_of(pinned, jnp.bfloat16, target)
        assert allocations.parts_staged(family, pinned, jnp.bfloat16, plain=True) is not None, pinned
        assert launch.legal(down, pinned, target), pinned


def test_an_amperes_gpt_oss_forward_takes_a_half_swizzle_width_beside_its_odd_widths():
    """gpt-oss's expert forward on an A100 (32 experts, 2880 wide: every width the widest swizzle divides it
    by is an odd number of 64-column rows) derives a width of the half swizzle's beside them
    (`derivation._derived_columns`: 64 x 160, which ran its grouped forward faster than the 64 x 192 its
    widest-swizzle widths gave and than 128 x 96); Qwen3-30B-A3B's down projection, 2048 wide (an even number
    of them), keeps the widest swizzle's widths."""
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


def test_a_hoppers_gpt_oss_kernel_gradient_takes_a_cooperative_tile_its_depth_leaves_partial():
    """gpt-oss's expert kernel gradient (2880 deep and wide: 2880 divides by no cooperative wgmma tile's 128
    rows) on an H100 derives a tile the launch takes (`legal`, `candidate`), and a two-consumer 128-row tile,
    its last row tile half past the depth (`mosaic_tgmm.ragged_rows`; row 2295: one consumer's 64 x 192 tile
    ran behind Triton's), is one it takes and lowers for CUDA; interpreted at a smaller depth no 128 rows
    divide (320), its value bitwise the gradient at a tile that divides it, each partial share's rows past the
    depth stored nowhere. A depth a cooperative tile divides keeps whole tiles. On an A100, a 192-row
    mma.sync tile's shares at a 264-deep depth (72 rows past the first share) give the exact gradient."""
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
        cooperative = tiling.Tiles(128, 192, 64, 2, 1, warpgroups=2, family="wgmma")
        assert 2880 % cooperative.block_m and launch.legal(bound, cooperative, target) and launch.candidate(
            bound, cooperative, target)
        lowered = functools.partial(mosaic_tgmm.tgmm, tiles=cooperative, out_dtype=jnp.float32,
                                    multiprocessors=132, interpret=False)
        # Lowered for an H100 whatever the lane's GPU: Mosaic reads the architecture from the abstract
        # device (an A100's default rejected the H100's barrier copy).
        mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
        with jax.sharding.use_abstract_mesh(mesh):
            jax.jit(lowered).trace(bf16((4096, 2880)), bf16((4096, 2880)),
                                   jax.ShapeDtypeStruct((16,), jnp.int32)).lower(lowering_platforms=("cuda",))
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
    """An A100's grouped forward (gpt-oss's up projection: 32768 rows over 32 experts, 2880 deep and wide)
    takes no two-consumer mma.sync tile whose blocks they split into no shares of their copies
    (`CpAsync.shares`), which its lowering refuses (`mosaic_sm80._filled`): at 128 x 192 x 32 the 32-deep
    step's [32, 192] matrix block splits into no two shares of whole 32-row chunks, nor its 192 columns into
    two of whole 128-byte swizzled rows; pinned there it raised at lowering. At a 64-deep step its [64, 192]
    block splits into two shares of 32 rows, and the launch takes it."""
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
    """A paired product's input gradient (row 2164) adds its first product into the second's epilogue
    (`gemm._added`) where that hook keeps the second on the launch its plain product takes (`_keeps_launch`:
    an H100's warpgroup MMA and an A100's mma.sync both count the hook); the same sum rounded once:
    interpreted on an H100 and an A100 through the template, the paired projection's input gradient bitwise
    the two products' fp32 sum rounded to the rows' dtype."""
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
                                            (jnp.bfloat16,), (jnp.bfloat16,), options), generation_name
        # Interpreted on the host's CPU, whatever GPU it has (row 7130).
        with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
              jax.default_device(jax.devices("cpu")[0])):
            [d_tokens] = jax.vjp(paired, tokens)[1](cotangents)
        np.testing.assert_array_equal(np.asarray(d_tokens), np.asarray(wide.astype(jnp.bfloat16)),
                                      err_msg=generation_name)


UNSEEN = {
    "ampere-class": targets.GpuTarget("sm80", "Unmeasured Ampere-class GPU", shared_limit=99 * 1024,
                                         multiprocessors=46, clock_hz=1.4e9, memory_bandwidth=0.45e12,
                                         host_links={}),
    "hopper-class": targets.GpuTarget("sm90", "Unmeasured Hopper-class GPU", shared_limit=180 * 1024,
                                         multiprocessors=78, clock_hz=1.6e9, memory_bandwidth=2.4e12,
                                         host_links={}),
}
"""GPUs no row measured, one of each family: an Ampere-class part with fewer multiprocessors and the
smaller block of an sm86 than an A100's, and a Hopper-class one with fewer multiprocessors, a smaller
block and another L2 bandwidth than an H100's."""


@INTERPRETS
def test_a_tile_of_192_columns_stages_every_column_it_writes():
    """A consumer stages its bf16 output in chunks of at most 128 columns that divide its tile: a 192-column
    tile, one warpgroup or two, writes all of its columns, each a value its exact products admit."""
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


HERE = here()


def ampere(generation_name: str = "sm80"):
    """The assumed device an mma.sync test runs on: the process's own Ampere-class GPU, else
    `generation_name`'s, which a CPU interprets."""
    return generation.assumed(generation_name if HERE == "cpu" else None)


def halved(acc, bias):
    return (acc + bias[None, :]).astype(jnp.bfloat16)


def twice(acc, bias):
    del bias
    return (acc * 2).astype(jnp.bfloat16)


@pytest.mark.mesh(devices=8)
def test_a_ragged_products_portable_route_places_its_output_on_an_explicit_mesh():
    """XLA's ragged products on a CPU (`gemm.gemm` and its reverse pass, `gemm.gemm_t`, the portable route a
    fused producer's analysis replays) of rows an Explicit data axis splits, as a device step's are
    (test_device_image_augmentation): JAX infers no placement for a ragged dot, so each states its own
    (`xla_products.ragged_placement`): the forward's and the input gradient's rows split as the tokens'
    are, the kernel gradient's sum over the split rows whole; a replicated operand on that mesh, placed too.
    Integers, so each value is the unplaced program's bit for bit; and of no rows, each the empty product,
    the kernel gradient each group's zeros."""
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
    for found in (split, replicated):
        for got, want in zip(found, expected, strict=True):
            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    empty = jax.jit(products)(tokens[:0], cotangent[:0], jnp.zeros((2,), jnp.int32))
    for got, want in zip(empty, (cotangent[:0], tokens[:0], jnp.zeros_like(kernel), jnp.zeros_like(kernel)),
                         strict=True):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize(("name", "layered"), [("sm90", False), ("sm90", True), ("sm100", True)],
                         ids=["h100", "h100-stack-layer", "b200-stack-layer"])
@pytest.mark.parametrize("scattered", [False, True])
def test_a_gathered_projections_reverse_pass_reads_its_rows_where_they_lie(scattered, name, layered):
    """`a_gathered_projection_is_its_gathered_rows_projection` through the template, interpreted (row 1376's
    reverse pass): on an H100 the kernel gradient reads the tokens through the gather table and a scattered
    product's cotangent through its slots (`gemm_t`'s `gather`), and the input gradient reads that cotangent
    through the slots (`gemm`'s `gather`), none of them gathered first; `layered`, the matrices a stack's
    layer read in place (row 5391), the pair one launch on an H100 and its two products apart on a B200
    (tcgen05's bundles take no pair, `Family.takes_pairs`: `gemm._apart`, each product at the layer). bf16
    throughout, so each gradient is the template's own product (an fp32 cotangent's would be XLA's);
    integer values, so every sum is exact whatever tile each launch derives, and each side's one rounding
    the same."""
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
    """The projection of `tokens[gather]` (72 slots of 40 tokens, three groups, one empty, rows past them),
    its value, its tangent and its reverse pass (each token's cotangent the sum of the slots reading it, a
    token no slot reads zero), bitwise the projection of the rows gathered first, paired; `scattered`, each
    row written at its entry of a permutation, bitwise those rows put there after, its cotangents read
    back through it, a token's cotangent its routes' summed exactly and rounded once (row 12396); with
    `layer`, `matrices` two stacks read at that layer (`gemm`'s `layer`), bitwise the
    layer's matrices' projection, each stack's gradient that layer's, every other zero; and an unpaired one
    whose epilogue reads its accumulator through its rounding alone, the rounding a named output (`gemm`'s
    `named`, row 7131's residual), its reverse pass bitwise the gathered rows' (the saved output read back
    where its rows landed: the scattered product's P0, [[4], [2]] for [[2], [4]]). Its outputs, tangents and
    cotangents are in the tokens' dtype, the cotangents integers."""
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
    """One-consumer `mma.sync` grouped tiles (`tiles.sharing == 1`) bind `group.actual_end - row_start` onto
    `family.bounded` (`_row_bound`), emitting runtime `int32` row-bound operands on every native `mma` (none
    on dense), holding check 1 on `[64, 64]` and unaligned+zero-row `[48, 0, 35, 45]` groupings, and
    compiling spill-free on `sm80` (rows 5623, 7091)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    tile_128 = tiling.Tiles(128, 128, 32, 3, 1, warpgroups=1, family="mma.sync")
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    with (generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic"),
          tuning.pinned({grouped_matmul.MosaicGmm: tile_128})):
        grouped_graph = jax.make_jaxpr(
            lambda x, w, s: gemm.gemm(x, w, s, out_dtype=jnp.bfloat16)
        )(bf16((192, 64)), bf16((3, 64, 128)), jax.ShapeDtypeStruct((3,), jnp.int32))
        dense_graph = jax.make_jaxpr(
            lambda x, w: gemm.gemm(x, w, None, out_dtype=jnp.bfloat16)
        )(bf16((128, 64)), bf16((64, 128)))
    grouped_mmas = [eq for eq in equations(grouped_graph, platform="cuda") if eq.primitive.name == "mma"]
    dense_mmas = [eq for eq in equations(dense_graph, platform="cuda") if eq.primitive.name == "mma"]
    assert grouped_mmas and all(
        len(eq.invars) == 4 and eq.invars[3].aval.dtype == jnp.int32 and eq.invars[3].aval.shape == ()
        for eq in grouped_mmas), grouped_mmas
    assert dense_mmas and all(len(eq.invars) == 3 for eq in dense_mmas), dense_mmas

    # Verify the typed mma_p row bound derives from group metadata (`actual_end - row_start`, clipped), not a
    # constant (rows 5623, 7091).
    from jax.extend import core as jcore

    bound_ops: list[set[str]] = []

    def _trace_mma_bounds(jaxpr, outer_defs: dict, outer_bind: dict):
        defs = {**outer_defs}
        platform_idx: dict = {}
        for eqn in jaxpr.eqns:
            for outv in eqn.outvars:
                defs[outv] = eqn
            if eqn.primitive.name == "platform_index":
                platforms = eqn.params.get("platforms", ())
                if "cuda" in platforms:
                    platform_idx[eqn.outvars[0]] = platforms.index("cuda")
                continue
            if eqn.primitive.name == "mma" and len(eqn.invars) == 4:
                seen_vars, stack, ops = set(), [eqn.invars[3]], set()
                while stack:
                    var = stack.pop()
                    if not isinstance(var, jcore.Var) or var in seen_vars:
                        continue
                    seen_vars.add(var)
                    if var in outer_bind:
                        stack.append(outer_bind[var])
                    if (producer := defs.get(var)) is not None:
                        ops.add(producer.primitive.name)
                        stack.extend(producer.invars)
                bound_ops.append(ops)
            if (eqn.primitive.name == "cond" and eqn.invars
                    and isinstance(eqn.invars[0], jcore.Var) and eqn.invars[0] in platform_idx):
                sub = eqn.params["branches"][platform_idx[eqn.invars[0]]]
                inner = sub.jaxpr if hasattr(sub, "jaxpr") else sub
                bind = {**outer_bind, **dict(zip(inner.invars, eqn.invars[1:], strict=False))}
                _trace_mma_bounds(inner, defs, bind)
                continue
            for value in eqn.params.values():
                subs = value if isinstance(value, (tuple, list)) else (value,)
                for sub in subs:
                    inner = sub.jaxpr if hasattr(sub, "jaxpr") else sub
                    if not hasattr(inner, "eqns"):
                        continue
                    bind = {**outer_bind}
                    for iv, ov in zip(inner.constvars, eqn.invars, strict=False):
                        bind[iv] = ov
                    for iv, ov in zip(inner.invars, eqn.invars[len(inner.constvars):], strict=False):
                        bind[iv] = ov
                    _trace_mma_bounds(inner, defs, bind)

    _trace_mma_bounds(grouped_graph.jaxpr, {}, {})
    assert bound_ops and all(
        "sub" in ops and bool({"max", "min", "clamp"} & ops)
        and bool({"get", "load", "gather", "dynamic_slice", "ref_get"} & ops)
        for ops in bound_ops), bound_ops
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

        with generation.assumed("sm80"):
            records = compile_mosaic_kernels(
                [KernelCase("sm80_row_idle_grouped",
                            lambda: (compiled, (bf16((192, 64)), bf16((3, 64, 128)), s_spec)))], "sm80")
        for rec in records:
            assert not rec.get("error"), rec
            assert rec["kernels"], rec
            assert all(k.get("spilled") == 0 for k in rec["kernels"]), rec


def test_an_amperes_transposed_walk_prefetches_where_its_panels_hold_in_l2():
    """Ampere's `CpAsync` reads a step's first fragments under the step before's last product on a
    transposed matrix (an input gradient) and on a dense kernel gradient only where the tile's operand
    panels over the walk's depth take at most half an L2 partition (`pricing.prefetch_held`): an A100's input
    gradients to 10,240 deep ran faster with it and those from 24,576 deep slower, its kernel gradients at
    8192 rows faster (row 14427); its forward prefetches at any depth, each with its registers at 32-deep
    steps (row 5271), and an interpreted kernel gradient none."""
    from dew.nn.kernels.templates.gemm import pricing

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
