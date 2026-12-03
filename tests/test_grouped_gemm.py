"""The grouped GEMM template's kernels and their choice: Dew's Mosaic GPU grouped matmuls for Hopper
(`dew.nn.kernels.templates.gemm.mosaic_gpu`), interpreted on the CPU, each output element held to its
exact products (check 2's native GEMM contract, tests/native_certificates.py); the MoE dispatcher's
implementations; and the cost model (`dew.nn.kernels.templates.cost`) on analytic launches."""

import dataclasses
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from certified import lane
from generation_support import INTERPRETS, here, lowers, on_the_host
from jax.sharding import Mesh
from native_certificates import forward_products, kernel_gradient_products, native_dot_holds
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
    tuning,
)
from dew.nn.kernels.templates.gemm import mosaic_gpu, pricing, tiling
from dew.nn.kernels.templates.gemm.hooks import ColumnLocal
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
    sizes = SIZES[sizes]
    x, w, dy, group = operands(sizes, dtype)
    fmt = FORMAT[dtype]
    forward = forward_products(x[:sum(sizes)], w, sizes, fmt)
    kernel_gradient = kernel_gradient_products(x, dy, sizes, fmt)
    arrays = [jnp.asarray(value, dtype) for value in (x, w, dy)]
    group_sizes = jnp.asarray(sizes, jnp.int32)
    # One warpgroup a tile at two row blocks, and two (CUTLASS's cooperative schedule; a pair of
    # multiprocessors the interpreter does not model, the GPU's tile gate runs).
    tiled = [tiling.Tiles(64, 64, 64, 2, 1, family='wgmma'),
             tiling.Tiles(128, 64, 64, 2, 1, family='wgmma'),
             tiling.Tiles(128, 64, 64, 2, 1, warpgroups=2, family='wgmma'),
             tiling.Tiles(128, 256, 64, 2, 1, warpgroups=2, family='wgmma')]
    for tiles, transpose in itertools.product(tiled, (False, True)):
        matrix = jnp.swapaxes(arrays[1], 1, 2) if transpose else arrays[1]
        got = mosaic_gpu.gmm(arrays[0], matrix, group_sizes, tiles=tiles, transpose_rhs=transpose,
                             out_dtype=dtype, multiprocessors=1, interpret=grouped_launch.INTERPRETED)
        routed(got, group, forward, fmt, f"forward {tiles} transpose={transpose}")
    for tiles in (tiling.Tiles(64, 64, 64, 2, 1, family='wgmma'),
                  tiling.Tiles(64, 64, 128, 2, 1, family='wgmma'),
                  tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family='wgmma'),
                  tiling.Tiles(128, 256, 64, 2, 1, warpgroups=2, family='wgmma')):
        got = mosaic_gpu.tgmm(arrays[0], arrays[2], group_sizes, tiles=tiles, out_dtype=jnp.float32,
                              multiprocessors=1, interpret=grouped_launch.INTERPRETED)
        for index, products in enumerate(kernel_gradient):
            held(got[index], products, FLOAT32, f"kernel gradient {tiles} of group {index}")


FORMAT = {jnp.bfloat16: BFLOAT16, jnp.float16: FLOAT16, jnp.float32: FLOAT32}


def held(got, products, out, label):
    """Every element of `got` a value its exact `products` admit, in `out` (`native_dot_holds`), at the
    lane's flushing (an interpreted kernel's sums are XLA's on the CPU)."""
    found = native_dot_holds(np.asarray(got, np.float64), products, out, lane().flushes)
    assert np.all(found), f"{label}: {np.size(found) - np.count_nonzero(found)} elements past their products"


def routed(got, group, products, out, label):
    """A grouped product's routed rows held to their exact `products` (`held`), its unrouted rows zero."""
    got = np.asarray(got, np.float64)
    assert not np.any(got[group < 0]), f"{label}: an unrouted row is not zero"
    held(got[group >= 0], products, out, label)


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


def test_a_16_bit_products_stated_dot_algorithm_reaches_xla():
    """A dense float16 product through Dew's selector's portable arm (`gemm.gemm`, `grouped_matmul` chosen
    `xla`, on this CPU) stating an explicit dot algorithm multiplies by it, as XLA's own dot does, where a
    precision level on 16-bit operands is the default product's: one XLA:CPU lacks (`F16_F16_F16`, its
    float16 accumulator) is refused as XLA's own dot refuses it, not run as the default product (audit
    K2-7), and one it has (`BF16_BF16_F32` on bfloat16 operands) is XLA's own dot with it."""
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
    which a pinned CUTLASS launch takes as a slice of the stack (row 4074's review). `prologued`, its rows
    scaled by a side of one value a row, `[rows, 1]` (an input-scaled MoE's routing weights), which a
    CUTLASS launch forms in XLA before its call (`grouped_cutlass._formed`), its gradient compared too
    (#3985's review)."""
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
    are, which held a dense kernel gradient within 0.98-1.00 of cuBLAS's error from float64 on an A100 and an
    H100 at depths of 128 to 2048 (M-EM-3; row 4331's 1.661x at depth 128 did not reproduce)."""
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
    memory: a B200 refused 262,160 bytes for the tile counted at `stages - 1` (row 4449)."""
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
        assert tile.stages * step <= generation.shared_budget(target)


def test_a_dense_kernel_gradient_xla_takes_is_its_own_dot():
    """A dense kernel gradient the selector gives XLA (an A100's declared cell, `grouped_matmul.DECLARED`,
    which DENSE1 timed as XLA's dot) runs XLA's own dot over its rows, as a dense forward does (`xla_dot`): no
    ragged dot of one group, which took an A100's gate_up weight gradient 470 ms against the template's 11.4
    (W121-a100), and its rows read as they are: a dense call routes every row, and a mask of them was a select
    XLA kept, up to 23% of the A100's XLA kernel gradient (M-NG-45-a100's 4B key)."""
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    with generation.assumed("sm80"), generation.routes() as routes:
        graph = jax.make_jaxpr(lambda x, dy: gemm.gemm_t(x, dy, None, out_dtype=jnp.bfloat16))(
            bf16((512, 256)), bf16((512, 384)))
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"xla"}, routes
    names = {equation.primitive.name for equation in equations(graph, platform="cuda")}
    assert "dot_general" in names and "ragged_dot_general" not in names, names
    masks = [equation for equation in equations(graph, platform="cuda")
             if equation.primitive.name == "select_n" and equation.outvars[0].aval.shape == (512, 256)]
    assert not masks, "a dense call's rows are selected whole before its product"
    assert graph.out_avals[0].shape == (1, 256, 384)


@pytest.mark.parametrize("product", ["forward", "input gradient", "kernel gradient"])
def test_an_amperes_gpt_oss_projection_routes_to_a_kernel_that_lowers(product):
    """gpt-oss-120b's expert projections (2880 wide and deep) on an A100, the selector unnamed: with the input
    gradient's declared Triton cell gone (505803b8e2) each product routes to a kernel that takes it and
    lowers for CUDA, never a refusal; on an A100 itself the template refused the forward it was named for
    (NS2295-CELLS2-a100, row 4474), where the unnamed call takes the next kernel."""
    sizes = jax.ShapeDtypeStruct((4,), jnp.int32)
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    x, w, dy = bf16((512, 2880)), bf16((4, 2880, 2880)), bf16((512, 2880))
    calls = {"forward": lambda x, w, dy, sizes: gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16),
             "input gradient": lambda x, w, dy, sizes: gemm.gemm(dy, w, sizes, transpose_rhs=True,
                                                                 out_dtype=jnp.bfloat16),
             "kernel gradient": lambda x, w, dy, sizes: gemm.gemm_t(x, dy, sizes, out_dtype=jnp.bfloat16)}
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm80")
    with generation.assumed("sm80"), jax.sharding.use_abstract_mesh(mesh), generation.routes() as routes:
        jax.jit(calls[product]).trace(x, w, dy, sizes).lower(lowering_platforms=("cuda",))
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"}, routes


def test_a_hoppers_gpt_oss_kernel_gradient_takes_a_cooperative_tile_its_depth_leaves_partial():
    """gpt-oss's expert kernel gradient (2880 deep and wide: 2880 divides by no cooperative wgmma tile's 128
    rows) on an H100 derives a tile the launch takes (`legal`, `candidate`), and a two-consumer 128-row tile,
    its last row tile half past the depth (`mosaic_gpu.ragged_rows`; row 2295: one consumer's 64 x 192 tile
    ran 1.79x Triton's time), is one it takes and lowers for CUDA; interpreted at a smaller depth no 128 rows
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
        lowered = functools.partial(mosaic_gpu.tgmm, tiles=cooperative, out_dtype=jnp.float32,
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
            return np.asarray(mosaic_gpu.tgmm(tokens, cotangent, groups, tiles=tiles, out_dtype=jnp.float32,
                                              multiprocessors=4, interpret=grouped_launch.INTERPRETED))

        np.testing.assert_array_equal(gradient(128, 2), gradient(64, 1))
    with generation.assumed("sm80"), on_the_host():
        tokens = jnp.asarray(rng.integers(-3, 4, size=(300, 264)), jnp.bfloat16)
        cotangent = jnp.asarray(rng.integers(-3, 4, size=(300, 64)), jnp.bfloat16)
        narrow = tiling.Tiles(192, 64, 32, 2, 1, family="mma.sync")
        got = mosaic_gpu.tgmm(tokens, cotangent, groups, tiles=narrow, out_dtype=jnp.float32,
                              multiprocessors=4, interpret=grouped_launch.INTERPRETED)
    # Every product and sum exact (small integers): each group's rows' tokens times their cotangent.
    ends = np.cumsum(np.asarray(groups))
    exact = np.stack([np.asarray(tokens, np.float64)[end - size:end].T @ np.asarray(cotangent, np.float64)[
        end - size:end] for end, size in zip(ends, np.asarray(groups), strict=True)])
    np.testing.assert_array_equal(np.asarray(got), exact)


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


def ragged_draw(seed):
    """The ragged sizes' rows, matrices and cotangent in bf16, at a seed (`operands`)."""
    x, w, dy, _ = operands(SIZES["ragged"], jnp.bfloat16, seed)
    return tuple(jnp.asarray(value, jnp.bfloat16) for value in (x, w, dy))


UNSEEN = {
    "ampere-class": generation.GpuTarget("sm80", "Unmeasured Ampere-class GPU", shared_limit=99 * 1024,
                                         multiprocessors=46, clock_hz=1.4e9, memory_bandwidth=0.45e12,
                                         host_links={}),
    "hopper-class": generation.GpuTarget("sm90", "Unmeasured Hopper-class GPU", shared_limit=180 * 1024,
                                         multiprocessors=78, clock_hz=1.6e9, memory_bandwidth=2.4e12,
                                         host_links={}),
}
"""GPUs no row measured, one of each family: an Ampere-class part with fewer multiprocessors and the
smaller block of an sm86 than an A100's, and a Hopper-class one with fewer multiprocessors, a smaller
block and another L2 bandwidth than an H100's."""


@INTERPRETS
@pytest.mark.parametrize("unseen", UNSEEN)
def test_a_gpu_no_one_measured_runs_the_tiles_its_facts_give_exactly(unseen):
    """On a GPU no row measured, each Mosaic GPU launch's tile is its family's, derived from the
    family's facts, the GPU's own and the call's extents, and fits the GPU's block, and the call takes
    it. Named there, the projection's forward and
    its gradients through them (the matrix frozen where the family runs no kernel gradient) are as exact
    as XLA's ragged dot from float64."""
    target = UNSEEN[unseen]
    family = generation.family(target.generation)

    def products(rows, depth, width, groups):
        # The forward, and its input and kernel gradients as the reverse pass launches them, each alone.
        sizes = jnp.full((groups,), rows // groups, jnp.int32)
        forward = functools.partial(gemm.gemm, group_sizes=sizes, out_dtype=jnp.bfloat16,
                                    precision="default", interpret_on_cpu=True)
        bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
        x, w, dy = bf16((rows, depth)), bf16((groups, depth, width)), bf16((rows, width))
        named = [(forward, (x, w)), (functools.partial(forward, transpose_rhs=True), (dy, w))]
        if target.wgmma:
            named.append((functools.partial(gemm.gemm_t, group_sizes=sizes, out_dtype=jnp.bfloat16,
                                            interpret_on_cpu=True), (x, dy)))
        return named

    # At a Qwen3 MoE projection's extents, traced (never run): each launch takes the tile it derives on
    # the GPU's facts.
    budget = generation.shared_budget(target)
    with (generation.assumed(target), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as launches):
        for product, shapes in products(65536, 2048, 1536, 128):
            jax.jit(product).trace(*shapes)
        for observed in launches:
            launch, tile, ba = observed.op, observed.config, observed.arguments
            if not isinstance(launch, grouped_matmul._Mosaic):
                continue
            assert tile.family == family and tile in launch.fitting(ba, target)
            assert launch.staged_bytes(ba, tile, target) <= budget
            assert tile == launch.derived(ba, target)

    sizes = SIZES["ragged"]
    group_sizes = jnp.asarray(sizes, jnp.int32)


    def held(w):
        # Where the family runs no kernel gradient, the matrix is frozen: the template forms no gradient
        # of it (a frozen operand's cotangent is never formed).
        return w if target.wgmma else jax.lax.stop_gradient(w)

    def projection(dtype=jnp.bfloat16):
        return lambda x, w: expert_projection(x, held(w), group_sizes, dtype, "xla", None)

    def through_mosaic(x, w, dy):
        with generation.assumed(target), generation.chosen(grouped_matmul="mosaic"):
            return with_gradients(lambda x, w: gemm.gemm(x, held(w), group_sizes, out_dtype=jnp.bfloat16,
                                                             precision="default",
                                                             interpret_on_cpu=True))(x, w, dy)

    with tuning.seen() as launches:
        assert_as_exact(through_mosaic, jax.jit(with_gradients(projection())), ragged_draw,
                        f"unseen {unseen}", seeds=SEEDS, truth_fn=with_gradients(projection(jnp.float64)))
    mosaic = [(observed.op, observed.arguments, observed.config) for observed in launches
              if isinstance(observed.op, grouped_matmul._Mosaic)]
    with generation.assumed(target):
        assert all(tile == launch.derived(ba, target) for launch, ba, tile in mosaic)


def _highest_on_h100(kernel: str, rows, matrices, group_sizes):
    """A grouped product's fp32 output at the highest precision through `kernel`, interpreted as an H100's."""
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel),
          jax.default_matmul_precision("highest")):
        return np.asarray(jax.jit(lambda x, w: gemm.gemm(x, w, group_sizes, out_dtype=jnp.float32,
                                                         interpret_on_cpu=True))(rows, matrices))


@INTERPRETS
def test_an_fp32_products_parts_keep_a_nonfinite_operand_whole():
    """An fp32 grouped product at the highest precision with the template named, interpreted as an H100's,
    runs as its operands' bf16 parts (`gemm._in_parts`): a row holding an infinity gives that row's
    infinities, and an infinity times a zero column NaN, as XLA's whole fp32 product gives them, where the
    parts saturated an infinity to finite values."""
    group_sizes = jnp.asarray([64, 64], jnp.int32)
    rows = jnp.ones((128, 128), jnp.float32).at[3, 5].set(jnp.inf)
    matrices = jnp.full((2, 128, 128), 2.0 ** -100, jnp.float32).at[0, 5, 7].set(0.0)

    parted, whole = (_highest_on_h100(kernel, rows, matrices, group_sizes) for kernel in ("mosaic", "xla"))
    np.testing.assert_array_equal(np.isinf(parted), np.isinf(whole))
    np.testing.assert_array_equal(np.isnan(parted), np.isnan(whole))
    assert np.isinf(parted[3]).sum() == 127 and np.isnan(parted[3, 7])


def test_a_mig_slice_keeps_its_generations_tensor_rate():
    """A SKU's catalogued peak lowers its generation's rate where its multiprocessors and clock would
    exceed it (a GeForce part's half-rate accumulation) and never raises it: an A100, whose catalogue
    peak its 108 multiprocessors and clock reach, and a slice of it reporting 14, keep 2048 FLOPs a
    clock each; a part whose peak is half its multiprocessors at the generation's rate (powers of two,
    so the halving is exact) takes half."""
    a100 = generation.TARGETS["sm80"]
    assert a100.tensor_rate("16bit") == 2048
    assert dataclasses.replace(a100, multiprocessors=14).tensor_rate("16bit") == 2048
    peaks = {"a half-rate part": {"bf16": 512 * 64 * 2.0 ** 31}}
    half = dataclasses.replace(generation.TARGETS["sm89"], device_kind="a half-rate part", multiprocessors=64,
                               clock_hz=2.0 ** 31, dense_peaks=peaks)
    assert half.tensor_rate("16bit") == 512


@pytest.mark.parametrize("block_m,block_n", [(64, 128), (128, 512)])
def test_a_cooperative_tile_refuses_what_its_consumers_cannot_compute(block_m, block_n):
    """A cooperative tile's two consumers each take half its rows in warpgroup MMAs (a multiple of 64
    rows by at most 256 columns): a tile whose halves are not that refuses."""
    with pytest.raises(ValueError):
        tiling.Tiles(block_m, block_n, 64, 2, 1, warpgroups=2, family='wgmma')


@INTERPRETS
def test_a_tile_of_192_columns_stages_every_column_it_writes():
    """A consumer stages its bf16 output in chunks of at most 128 columns that divide its tile: a 192-column
    tile, one warpgroup or two, writes all of its columns, each a value its exact products admit."""
    sizes = SIZES["ragged"]
    x, w, _, group = operands(sizes, jnp.bfloat16)
    wide = np.tile(w, (1, 1, 2))[..., :192]
    forward = forward_products(x[:sum(sizes)], wide, sizes)
    for warpgroups in (1, 2):
        tiles = tiling.Tiles(128, 192, 64, 2, 1, warpgroups=warpgroups, family='wgmma')
        got = mosaic_gpu.gmm(jnp.asarray(x, jnp.bfloat16), jnp.asarray(wide, jnp.bfloat16),
                             jnp.asarray(sizes, jnp.int32), tiles=tiles, transpose_rhs=False,
                             out_dtype=jnp.bfloat16, multiprocessors=1, interpret=grouped_launch.INTERPRETED)
        routed(got, group, forward, BFLOAT16, f"forward {tiles}")


HERE = here()


def ampere(generation_name: str = "sm80"):
    """The assumed device an mma.sync test runs on: the process's own Ampere-class GPU, else
    `generation_name`'s, which a CPU interprets."""
    return generation.assumed(generation_name if HERE == "cpu" else None)


@pytest.mark.parametrize("sizes", [(3, 2), (2, 2)])
def test_a_grouped_epilogue_of_no_depth_reads_each_rows_group(sizes):
    """A grouped product of no depth runs no launch, its zeros through the epilogue on whole arrays: its side
    operands by group read at each row as XLA's program reads them (`axes.at_rows`, row 4489), each row its
    group's bias, a row past the groups' the last's; a side operand by column as it is."""
    bias = jnp.asarray(np.arange(2 * 128).reshape(2, 128), jnp.float32)
    column = jnp.asarray(np.linspace(-1, 1, 128), jnp.float32)
    def added(acc, by_group, by_column):
        return acc + by_group + by_column

    tiles = tiling.Tiles(128, 128, 64, 2, 1, family="wgmma")
    got = mosaic_gpu.gmm(jnp.zeros((5, 0), jnp.bfloat16), jnp.zeros((2, 0, 128), jnp.bfloat16),
                         jnp.asarray(sizes, jnp.int32), tiles=tiles, transpose_rhs=False,
                         out_dtype=jnp.float32, multiprocessors=1, epilogue=added,
                         epilogue_operands=(bias, column),
                         epilogue_axes=(("groups", "columns"), ("columns",)))
    # Each row's group, the rows past the groups' the last group's.
    groups = np.concatenate([np.repeat(np.arange(2), sizes), np.full(5 - sum(sizes), 1)])
    np.testing.assert_array_equal(np.asarray(got), np.asarray(bias)[groups] + np.asarray(column)[None])


def halved(acc, bias):
    return (acc + bias[None, :]).astype(jnp.bfloat16)


def doubled_halves(acc, bias):
    return (acc * 2).astype(jnp.bfloat16), (acc + bias[None, :]).astype(jnp.bfloat16)


def twice(acc, bias):
    del bias
    return (acc * 2).astype(jnp.bfloat16)


def test_a_cooperative_tile_stores_each_of_several_outputs():
    """A cooperative tile's consumers stage every output at once: a two-output epilogue's outputs, each its
    own staging buffer, on par with the plain program's two over the draws (check 1), truth the product
    and its epilogue in float64 (eagerly: the interpreter's ordered callbacks)."""
    bias = jnp.asarray(np.linspace(-1, 1, WIDTH), jnp.float32)
    sizes = jnp.asarray(SIZES["ragged"], jnp.int32)
    tiles = tiling.Tiles(128, 256, 64, 2, 1, warpgroups=2, family='wgmma')

    def draw(seed):
        x, w, _, _ = operands(SIZES["ragged"], jnp.bfloat16, seed)
        return jnp.asarray(x, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16)

    def run(x, w):
        return mosaic_gpu.gmm(x, w, sizes, tiles=tiles, transpose_rhs=False, out_dtype=jnp.bfloat16,
                              multiprocessors=1, interpret=grouped_launch.INTERPRETED,
                              epilogue=doubled_halves, epilogue_operands=(bias,),
                              epilogue_axes=(("columns",),), out_dtypes=(jnp.bfloat16, jnp.bfloat16))

    def plain(x, w):
        acc = jax.lax.ragged_dot(x, w, sizes, preferred_element_type=jnp.float32)
        return twice(acc, bias), halved(acc, bias)

    def truth(x, w):
        acc = jax.lax.ragged_dot(x, w, sizes, preferred_element_type=x.dtype)
        return acc * 2, acc + bias[None, :]

    assert_as_exact(run, jax.jit(plain), draw, "a cooperative tile's two outputs", seeds=SEEDS,
                    truth_fn=truth)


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


@pytest.mark.parametrize("layered", [False, True], ids=["matrices", "stack-layer"])
@pytest.mark.parametrize("scattered", [False, True])
def test_a_gathered_projection_is_its_gathered_rows_projection_in_every_order(scattered, layered):
    """`gemm.gemm`'s `gather` (row 1376) on a CPU (XLA's program): the projection of `tokens[gather]`, its
    value, its tangent and its reverse pass (each token's cotangent the sum of the slots reading it, a token
    no slot reads zero) bitwise the projection of the rows gathered first, plain and paired; `scattered`,
    each row written at its entry of a permutation (`scatter`), bitwise those rows put there after, its
    cotangents read back through it; `layered`, the matrices a stack's layer (a scanned MoE layer's gate and
    up over its gathered tokens, row 5391), bitwise that layer's matrices'; a gathered dense call, and a
    scattered dense one, refused."""
    rng = np.random.default_rng(3)
    tokens = jnp.asarray(rng.normal(size=(40, 64)), jnp.float32)
    matrices = jnp.asarray(rng.normal(size=(2, *((3,) if layered else ()), 3, 64, 32)) / 8, jnp.float32)
    layer = jnp.asarray(1, jnp.int32) if layered else None
    a_gathered_projection_is_its_gathered_rows_projection(tokens, matrices, rng, scattered=scattered,
                                                          layer=layer)
    table = jnp.asarray(rng.integers(0, 30, 72), jnp.int32)
    with pytest.raises(ValueError):
        gemm.gemm(tokens, matrices.reshape(-1, 64, 32)[0], None, out_dtype=jnp.float32, gather=table)
    with pytest.raises(ValueError):
        gemm.gemm(tokens, matrices.reshape(-1, 64, 32)[0], None, out_dtype=jnp.float32,
                  scatter=jnp.arange(40, dtype=jnp.int32))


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
    # the interpreter's work at 128 (row 8942: 130 s past its group's 120).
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
    for check in (lambda f: f(*operands), lambda f: jax.jvp(f, operands, tangents)):
        jax.tree.map(np.testing.assert_array_equal, check(fused), check(apart))
    pulled, pulled_apart = (jax.vjp(f, *operands)[1](cotangent) for f in (fused, apart))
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
    named_pulled, named_pulled_apart = (jax.vjp(f, *operands[:2])[1](cotangent) for f in (named_fused,
                                                                                          named_apart))
    with generation.chosen(grouped_matmul="xla"):  # fp32 rows: XLA's product, the law's
        _, widened = jax.vjp(lambda rows: named_apart(rows, operands[1]), operands[0].astype(jnp.float32))
    np.testing.assert_array_equal(np.asarray(named_pulled[1]), np.asarray(named_pulled_apart[1]))
    np.testing.assert_array_equal(np.asarray(named_pulled[0]),
                                  np.asarray(widened(cotangent)[0].astype(operands[0].dtype)))


def test_mosaic_completed_starts_unstarted_gathered_b200_producer():
    """Pinning an unstarted gathered B200 tile completes it to a legal producer share and lowers the same
    producer allocation in `launch_of` (rows 7083, 11897)."""
    from dew.nn.kernels.templates.gemm import tiling

    launch = grouped_matmul.MosaicGmm()
    ba = launch.bind(jax.ShapeDtypeStruct((4096, 1024), jnp.bfloat16),
                     jax.ShapeDtypeStruct((4, 1024, 1024), jnp.bfloat16),
                     jax.ShapeDtypeStruct((4,), jnp.int32), (), (), None, None,
                     jax.ShapeDtypeStruct((4096,), jnp.int32),
                     out_dtype="bfloat16", trans_rhs=False, interpret=False)
    unstarted = tiling.Tiles(128, 128, 64, 4, 1, warpgroups=1, family="tcgen05")
    with generation.assumed("sm100"), tuning.pinned({grouped_matmul.MosaicGmm: unstarted}):
        sm100 = generation.gpu_target()
        pinned = launch.pinned(ba)
        planned = launch.launch_of(ba, pinned, sm100)
    assert pinned is not None and pinned.producers.of(launch.KERNEL) is not None
    assert launch.legal(ba, pinned, sm100)
    assert planned.producer == pinned.producers.of(launch.KERNEL)


def test_mosaic_planning_uses_explicit_target_not_ambient_gpu():
    """Passing an explicit `target` to `MosaicGmm.derived`, `legal`, `takes`, `launch_of` and `staged_bytes`
    plans for that target, including its recorded refusals, rather than the ambient `generation.gpu_target()`
    (row 10986)."""
    from dew.nn.kernels.templates import report

    launch = grouped_matmul.MosaicGmm()
    ba = launch.bind(jax.ShapeDtypeStruct((4096, 1024), jnp.bfloat16),
                     jax.ShapeDtypeStruct((4, 1024, 1024), jnp.bfloat16),
                     jax.ShapeDtypeStruct((4,), jnp.int32),
                     out_dtype="bfloat16", trans_rhs=False, interpret=False)
    sm86 = generation.gpu_target("sm86")
    with generation.assumed("sm86"):
        expected_tile = launch.derived(ba, sm86)
        assert expected_tile is not None
        expected_staged = launch.staged_bytes(ba, expected_tile, sm86)
        expected_launch = launch.launch_of(ba, expected_tile, sm86)
        sm86_identity = report._identity(launch, ba, sm86)
    with generation.assumed("sm80"):
        got_tile = launch.derived(ba, sm86)
        assert got_tile == expected_tile
        assert launch.legal(ba, got_tile, sm86) and launch.takes(ba, got_tile, sm86)
        assert launch.staged_bytes(ba, got_tile, sm86) == expected_staged
        assert launch.launch_of(ba, got_tile, sm86).most == expected_launch.most
        with report.refusals():
            report.refuse([(sm86_identity, expected_tile, (launch.KERNEL,))])
            assert not launch.legal(ba, expected_tile, sm86)
            assert not launch.takes(ba, expected_tile, sm86)


@lowers("sm90")
def test_gemm_register_model_fits_sm90_epilogue_and_tgmm_census():
    """The GEMM register model holds legal multi-output epilogues and `dew_tgmm` spill-free under sm90 ptxas
    while refusing wide multi-output tiles past the single-warpgroup budget, but where their hook is declared
    column-local (read out 64 columns at a time), and scopes wgmma `tgmm` scalar addressing away from
    tcgen05 (rows 8723, 11946, 11947, 1958)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    gmm, tgmm = grouped_matmul.MosaicGmm(), grouped_matmul.MosaicTgmm()
    sm90, sm100 = generation.gpu_target("sm90"), generation.gpu_target("sm100")
    x = jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((1, 4096, 14336), jnp.bfloat16)
    dy = jax.ShapeDtypeStruct((4096, 14336), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed("sm90"):
        two_out_hooks = grouped_matmul.Hooks(
            epilogue=lambda acc: (acc.astype(jnp.bfloat16), (acc + 1.0).astype(jnp.bfloat16)),
            out_dtypes=("bfloat16", "bfloat16"))
        ba_two = gmm.bind(x, w, sizes, out_dtype="bfloat16", trans_rhs=False, interpret=False,
                          hooks=two_out_hooks)
        def mixed(acc):
            return acc.astype(jnp.bfloat16), acc + 1.0

        wide_last = grouped_matmul.Hooks(epilogue=mixed, out_dtypes=("bfloat16", "float32"))
        ba_wide_last = gmm.bind(x, w, sizes, out_dtype="bfloat16", trans_rhs=False, interpret=False,
                                hooks=wide_last)
        # Declared column-local (`hooks.ColumnLocal`), its tile read out 64 columns at a time.
        ba_local = gmm.bind(x, w, sizes, out_dtype="bfloat16", trans_rhs=False, interpret=False,
                            hooks=dataclasses.replace(wide_last, epilogue=ColumnLocal(mixed)))
        ba_dw = tgmm.bind(x, dy, sizes, out_dtype="float32", interpret=False, dense=False)
        t256 = tiling.Tiles(64, 256, 64, 3, 56, warpgroups=1, family="wgmma")
        # 128-col mixed (bf16, fp32) exercises per-output staging widths: 64-col bf16 and 32-col fp32.
        t128 = tiling.Tiles(64, 128, 64, 3, 56, warpgroups=1, family="wgmma")
        assert gmm.legal(ba_two, t256, sm90)
        # Read out whole, the wide mixed tile is past one warpgroup's registers; a column-local hook's, 64
        # columns at a time, is within them and compiles spill-free (row 1958).
        assert not gmm.legal(ba_wide_last, t256, sm90)
        assert gmm.legal(ba_local, t256, sm90)
        assert gmm.legal(ba_wide_last, t128, sm90)
        assert tgmm.legal(ba_dw, t256, sm90)
        cases = [
            KernelCase("two_out_64x256", lambda: gmm.lowering(ba_two, t256)),
            KernelCase("mixed_local_64x256", lambda: gmm.lowering(ba_local, t256)),
            KernelCase("mixed_64x128", lambda: gmm.lowering(ba_wide_last, t128)),
            KernelCase("tgmm_64x256", lambda: tgmm.lowering(ba_dw, t256)),
        ]
        records = compile_mosaic_kernels(cases, "sm90")
    for rec in records:
        assert not rec.get("error"), rec
        assert rec["kernels"], rec
        assert all(k.get("spilled") == 0 for k in rec["kernels"]), rec
    with generation.assumed("sm100"):
        t128_b200 = tiling.Tiles(128, 128, 64, 3, 1, warpgroups=1, family="tcgen05")
        ba_dw_b200 = tgmm.bind(x, dy, sizes, out_dtype="float32", interpret=False, dense=True)
        assert tgmm.legal(ba_dw_b200, t128_b200, sm100)


@pytest.mark.parametrize("tpu_name", ["v5e", "v6e"])
def test_tpu_gemm_derives_legal_vmem_bounded_tiles_from_step_seconds(tpu_name):
    """On TPU v5e and v6e (`mxu`), `MosaicGmm` and `MosaicTgmm` derive legal VMEM-bounded tiles through the
    shared `pricing.step_seconds` cost model (rows 10152, 11944)."""
    from dew.nn.kernels.templates.gemm import derivation

    target = generation.gpu_target(tpu_name)
    gmm, tgmm = grouped_matmul.MosaicGmm(), grouped_matmul.MosaicTgmm()
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed(tpu_name):
        for depth, width in ((4096, 4096), (4096, 28672), (5120, 6144), (5120, 7168)):
            x = jax.ShapeDtypeStruct((8192, depth), jnp.bfloat16)
            w = jax.ShapeDtypeStruct((1, depth, width), jnp.bfloat16)
            w_t = jax.ShapeDtypeStruct((1, depth, width), jnp.bfloat16)
            dy = jax.ShapeDtypeStruct((8192, width), jnp.bfloat16)
            for ba_gmm in (
                gmm.bind(x, w, sizes, out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True),
                gmm.bind(dy, w_t, sizes, out_dtype="bfloat16", trans_rhs=True, interpret=False, dense=True),
            ):
                tile = gmm.derived(ba_gmm, target)
                assert tile is not None and gmm.legal(ba_gmm, tile, target)
                assert gmm.staged_bytes(ba_gmm, tile, target) <= target.scoped_vmem
            ba_dw = tgmm.bind(x, dy, sizes, out_dtype="float32", interpret=False, dense=True)
            tile_dw = tgmm.derived(ba_dw, target)
            assert tile_dw is not None and tgmm.legal(ba_dw, tile_dw, target)
            assert tgmm.staged_bytes(ba_dw, tile_dw, target) <= target.scoped_vmem
        # Verify unified `pricing.step_seconds` prices deeper K cheaper than collapsed 128-K on TPU.
        t_deep = tiling.Tiles(512, 1024, 1024, 2, 1, warpgroups=1, family="mxu")
        t_shallow = tiling.Tiles(512, 1024, 128, 2, 1, warpgroups=1, family="mxu")
        fam = pricing.family_of(t_deep, jnp.bfloat16)
        assert (derivation._tile_cost(t_deep, family=fam, target=target, dtype=jnp.bfloat16,
                                      rows=8192, width=4096, padded=False)
                < derivation._tile_cost(t_shallow, family=fam, target=target, dtype=jnp.bfloat16,
                                        rows=8192, width=4096, padded=False))


@lowers("sm80")
def test_sm80_prefetch_registers_and_tgmm_prefetch_predicate():
    """On sm80 (`mma.sync`), `pricing.prefetch_registers` rejects spilling `64x320` forward tiles while
    holding `128x128` forward and prefetching unstaged dense `tgmm` spill-free under ptxas (rows 5271,
    11947)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels


    sm80 = generation.gpu_target("sm80")
    gmm, tgmm = grouped_matmul.MosaicGmm(), grouped_matmul.MosaicTgmm()
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed("sm80"):
        x = jax.ShapeDtypeStruct((8192, 4096), jnp.bfloat16)
        w = jax.ShapeDtypeStruct((1, 4096, 14336), jnp.bfloat16)
        dy = jax.ShapeDtypeStruct((8192, 14336), jnp.bfloat16)
        ba_fwd = gmm.bind(x, w, sizes, out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True)
        ba_fwd_interp = gmm.bind(x, w, sizes, out_dtype="bfloat16", trans_rhs=False, interpret=True,
                                 dense=True)
        ba_dw = tgmm.bind(x, dy, sizes, out_dtype="float32", interpret=False, dense=True)
        ba_dw_interp = tgmm.bind(x, dy, sizes, out_dtype="float32", interpret=True, dense=True)
        t320 = tiling.Tiles(64, 320, 32, 5, 8, warpgroups=1, family="mma.sync")
        t128 = tiling.Tiles(128, 128, 32, 5, 8, warpgroups=1, family="mma.sync", programs=2)
        t128_k64 = tiling.Tiles(128, 128, 64, 3, 8, warpgroups=1, family="mma.sync")
        assert not gmm.legal(ba_fwd, t320, sm80)
        assert gmm.legal(ba_fwd, t128, sm80)
        fam = pricing.family_of(t128, jnp.bfloat16)
        assert pricing.prefetch_registers(fam, t128, ba=ba_fwd) == 16
        assert gmm.registers(ba_fwd, t128, sm80) == gmm.registers(ba_fwd_interp, t128, sm80) + 16
        # TGMM skips fragment prefetch registers entirely at the call site.
        assert tgmm.registers(ba_dw, t128, sm80) == tgmm.registers(ba_dw_interp, t128, sm80)
        cases = [
            KernelCase("sm80_fwd_128x128x32", lambda: gmm.lowering(ba_fwd, t128)),
            KernelCase("sm80_dw_128x128x32", lambda: tgmm.lowering(ba_dw, t128)),
            KernelCase("sm80_dw_128x128x64", lambda: tgmm.lowering(ba_dw, t128_k64)),
        ]
        records = compile_mosaic_kernels(cases, "sm80")
    for rec in records:
        assert not rec.get("error"), rec
        assert all(k.get("spilled") == 0 for k in rec["kernels"]), rec


def test_explicit_target_derivation_sm120_and_refusal_under_mismatched_ambient_gpu():
    """Deriving and pricing `MosaicGmm` for an explicit `target` reads that target's bundle (`MmaFed` 60
    held regs on sm120 vs 65 on sm100) and explicit-target refusals regardless of the ambient GPU, with no
    `_with_target` override (rows 12011, 11889)."""
    from dew.nn.kernels.templates import report

    gmm = grouped_matmul.MosaicGmm()
    assert not hasattr(gmm, "_with_target")
    sm120 = generation.gpu_target("sm120")
    sm86 = generation.gpu_target("sm86")
    x = jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((1, 4096, 4096), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    ba = gmm.bind(x, w, sizes, out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True)

    with generation.assumed("sm120"):
        expected_tile = gmm.derived(ba, sm120)
        assert expected_tile is not None
        expected_regs = gmm.registers(ba, expected_tile, sm120)

    for ambient in ("sm90", "sm100"):
        with generation.assumed(ambient):
            got_tile = gmm.derived(ba, sm120)
            assert got_tile == expected_tile
            assert gmm.registers(ba, expected_tile, sm120) == expected_regs

    # Explicit-target refusal recorded under sm86 is honored when deriving for sm86 under ambient sm90.
    with report.refusals():
        with generation.assumed("sm86"):
            first = gmm.derived(ba, sm86)
            assert first is not None
            sm86_id = report._identity(gmm, ba, sm86)
        report.refuse([(sm86_id, first, frozenset({gmm.KERNEL}))])
        with generation.assumed("sm90"):
            stepped = gmm.derived(ba, sm86)
            assert stepped != first


def test_explicit_target_b200_gathered_settles_under_ambient_sm80():
    """Deriving and settling a B200 (`sm100`) gathered tile under ambient `sm80` binds `sm100`'s
    register/raise facts via `generation.as_target(target)` instead of crashing on Ampere's `None` raises
    (row 12098)."""
    from dew.nn.kernels.templates import resources
    from dew.nn.kernels.templates.gemm import producers

    launch = grouped_matmul.MosaicGmm()
    sm100 = generation.gpu_target("sm100")
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((2,), jnp.int32)
    gather = jax.ShapeDtypeStruct((256,), jnp.int32)
    ba = launch.bind(bf16((256, 256)), bf16((2, 256, 256)), sizes, (), (), None, None, gather,
                     out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=False)
    # Cold cache under ambient sm80 first so `_DERIVED` cannot mask derivation or producer settlement.
    with generation.assumed("sm80"):
        got = launch.derived(ba, sm100)
        assert got is not None and got.producers.of(launch.KERNEL) is not None
        assert launch.legal(ba, got, sm100)
        unsettled = dataclasses.replace(got, producers=resources.Producers())
        assert not launch._refused(ba, unsettled, sm100)
        assert producers.settled(launch, ba, unsettled, sm100) == got
    with generation.assumed("sm100"):
        want = producers.settled(launch, ba, unsettled, sm100)
        assert launch.legal(ba, got, sm100)
    assert got == want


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
