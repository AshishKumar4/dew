"""The GEMM template's kernel gradient (`mosaic_tgmm.tgmm`, dW = x^T dy) on each instruction family,
interpreted on the CPU: a dense call's stages read as loaded, and an exactly summed gradient's depth split."""


import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS, lowers
from jax.sharding import Mesh
from reference_error import assert_as_exact
from test_gemm_template import normed

from dew.nn.kernels import gemm, generation, grouped_launch, grouped_matmul, tuning
from dew.nn.kernels.templates import refusals
from dew.nn.kernels.templates.gemm import allocations, mosaic_tgmm, pricing, tiling
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.kernel


@INTERPRETS
@pytest.mark.parametrize("rows", [229, 256])
def test_a_dense_kernel_gradient_of_two_consumers_rotates_its_ring_and_sums_every_row(rows):
    """`_tgmm_scheduled`'s `dense_steps` stated to its walk, so `_Walk.rotates`; 229 rows: eight steps,
    not a rotation's multiple, its last 5 rows its group's alone: the stated bounds zero past them."""
    draw = np.random.default_rng(2253)
    x = jnp.asarray(draw.integers(-3, 4, (rows, 128)), jnp.bfloat16)
    dy = jnp.asarray(draw.integers(-3, 4, (rows, 64)), jnp.bfloat16)
    tiles = tiling.Tiles(128, 64, 32, 3, 1, warpgroups=2, family="mma.sync")
    with generation.assumed("sm80"):
        dw = mosaic_tgmm.tgmm(x, dy, jnp.asarray([rows], jnp.int32), tiles=tiles, out_dtype=jnp.float32,
                             multiprocessors=1, interpret=grouped_launch.INTERPRETED, dense=True)
    np.testing.assert_array_equal(np.asarray(dw)[0], np.asarray(x, np.float32).T @ np.asarray(dy, np.float32))


@pytest.mark.parametrize("rows", [229, 256])
def test_a_dense_kernel_gradient_with_a_prologue_lowers_for_an_a100(rows):
    """`mosaic_tgmm.tgmm` (dense): its stated rows a static of its launch, so its steps' bounds are
    kernel constants, not a captured scalar read as a buffer; 229 rows leave a partial last step."""
    def scaled(stage, scale):
        return (stage * scale).astype(stage.dtype)

    tiles = tiling.Tiles(128, 128, 32, 3, 1, warpgroups=2, family="mma.sync")

    def dw(x, dy, scale):
        return mosaic_tgmm.tgmm(x, dy, jnp.asarray([rows], jnp.int32), tiles=tiles, out_dtype=jnp.float32,
                               multiprocessors=1, interpret=False, dense=True, prologue=scaled,
                               prologue_operands=(scale,), prologue_axes=(("depth",),))

    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    operands = bf16((rows, 128)), bf16((rows, 128)), jax.ShapeDtypeStruct((128,), jnp.float32)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm80")
    with generation.assumed("sm80"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(dw).trace(*operands).lower(lowering_platforms=("cuda",))


@INTERPRETS
def test_a_kernel_gradient_of_cotangents_side_by_side_is_each_ones_own():
    """`tgmm`'s `beside`: a gated MLP's gate and up kernel gradients, one launch reading the rows once;
    small integers keep every product and sum exact; a width of no whole column tile refused."""
    draw = np.random.default_rng(1958)
    x = jnp.asarray(draw.integers(-2, 3, (256, 128)), jnp.bfloat16)
    gate, up = (jnp.asarray(draw.integers(-2, 3, (256, width)), jnp.bfloat16) for width in (64, 128))
    tiles = tiling.Tiles(128, 64, 64, 2, 1, warpgroups=1, family="wgmma")
    run = functools.partial(mosaic_tgmm.tgmm, group_sizes=jnp.asarray([256], jnp.int32), tiles=tiles,
                            out_dtype=jnp.float32, multiprocessors=2, interpret=grouped_launch.INTERPRETED,
                            dense=True)
    with generation.assumed("sm90"):
        side_by_side = run(x, gate, beside=(up,))
        apart = (run(x, gate), run(x, up))
        with pytest.raises(ValueError):
            run(x, gate, beside=(up[:, :96],))
    for got, own, dy in zip(side_by_side, apart, (gate, up), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(own))
        product = np.asarray(x, np.float32).T @ np.asarray(dy, np.float32)
        np.testing.assert_array_equal(np.asarray(got)[0], product)
    # A cotangent of 160-column blocks (320 bytes a row, no whole number of the widest swizzle's 128) staged
    # in parts (`allocations.column_parts`: 128 at the widest swizzle, 32 at their own), a product and an
    # accumulator a part; and the swapped launch at that tile (`(dy.T x).T`): each the product bitwise, both
    # lowered for a GH200.
    wide = jnp.asarray(draw.integers(-2, 3, (256, 320)), jnp.bfloat16)
    parted = tiling.Tiles(128, 160, 64, 2, 1, warpgroups=2, family="wgmma", staging=(32, 2))
    swapped = grouped_matmul.MosaicTgmm().replace(config=dataclasses.replace(parted, swapped=True))
    sizes = jnp.asarray([256], jnp.int32)

    def both(x, wide, interpret):
        return (run(x, wide, tiles=parted, interpret=interpret),
                swapped(wide, x, sizes, out_dtype="float32", interpret=bool(interpret), dense=True))

    with generation.assumed("sm90"):
        family = pricing.family_of(parted, jnp.bfloat16)
        assert allocations.column_parts(family, 160, jnp.bfloat16) == (128, 32)
        parts, flipped = both(x, wide, grouped_launch.INTERPRETED)
    plain = np.asarray(x, np.float32).T @ np.asarray(wide, np.float32)
    np.testing.assert_array_equal(np.asarray(parts)[0], plain)
    np.testing.assert_array_equal(np.asarray(flipped)[0], np.asarray(parts)[0].T)
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(functools.partial(both, interpret=False)).trace(bf16((256, 128)), bf16((256, 320))).lower(
            lowering_platforms=("cuda",))


@INTERPRETS
def test_a_kernel_gradient_of_uneven_groups_at_160_columns_zeroes_each_neighbours_last_piece():
    """A grouped kernel gradient (`gemm.gemm_t`) of 1024 rows in groups of 513 and 511 into 320 columns at a
    B300's tile 160 columns wide, its rewriting role zeroing the neighbouring group's rows of its stages a
    swizzled row's 64 columns at a time, its last piece the 32 left (`boundaries.zeroed_pieces`,
    `stores.column_spans`), interpreted, each group's product bitwise, where its last view ran 32 columns past
    its stage (row 18022)."""
    name, tile = "sm103", tiling.Tiles(128, 160, 64, 3, 1, family="tcgen05")
    draw = np.random.default_rng(18022)
    x = jnp.asarray(draw.integers(-2, 3, (1024, 128)), jnp.bfloat16)
    dy = jnp.asarray(draw.integers(-2, 3, (1024, 320)), jnp.bfloat16)
    with (generation.assumed(name), generation.chosen(grouped_matmul="mosaic"),
          tuning.pinned({grouped_matmul.MosaicTgmm: tile})):
        got = gemm.gemm_t(x, dy, jnp.asarray([513, 511], jnp.int32), out_dtype=jnp.float32,
                          interpret_on_cpu=True)
    rows, cotangent = np.asarray(x, np.float32), np.asarray(dy, np.float32)
    want = np.stack([rows[:513].T @ cotangent[:513], rows[513:].T @ cotangent[513:]])
    np.testing.assert_array_equal(np.asarray(got), want)


@COMPILES_ON_CPU
@pytest.mark.parametrize(("name", "width"), [pytest.param("sm103", 320, marks=lowers("sm103")),
                                             pytest.param("sm80", 32, marks=lowers("sm80"))])
def test_a_grouped_kernel_gradients_clipped_zeroing_compiles_within_its_resources(name, width):
    """A grouped kernel gradient's launch (`MosaicTgmm`, 1024 rows of 128 features in two groups) compiled
    off the GPU it names by every CUDA build's ptxas, its kernel within its resources: a B300's 128 x 160
    tile, its rewriting role zeroing its stages' last 32-column piece through its own view, and an A100's
    tile its planner derives for a 32-column cotangent, its consumers zeroing a stage narrower than a
    swizzled row's 64 columns as one piece (`boundaries.zeroed_pieces`, row 18022)."""
    from test_kernel_configs import _compile_tiles

    op = grouped_matmul.MosaicTgmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    shapes = (bf16((1024, 128)), bf16((1024, width)), jax.ShapeDtypeStruct((2,), jnp.int32))
    with generation.assumed(name):
        ba = op.bind(*shapes, out_dtype="float32", interpret=False)
        tile = (tiling.Tiles(128, 160, 64, 3, 1, family="tcgen05") if name == "sm103"
                else op.eligible_tile(ba, generation.gpu_target()))
    assert isinstance(tile, tiling.Tiles) and tile.block_n % 64, tile
    _compile_tiles(name, op, ba, [(f"a grouped kernel gradient of {tile.block_n} columns", tile)])


def test_a_swapped_gradient_prices_its_actual_walk_and_the_output_transpose():
    op = grouped_matmul.MosaicTgmm()
    x, dy = (jax.ShapeDtypeStruct((8192, n), jnp.bfloat16) for n in (2560, 1024))
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        opts = {"out_dtype": "bfloat16", "interpret": False, "dense": True}
        forward = op.bind(x, dy, sizes, **opts)
        reverse = op.bind(dy, x, sizes, **opts)
        tile = tiling.Tiles(128, 160, 64, 3, 1, family="wgmma")
        swapped = dataclasses.replace(tile, swapped=True)
        assert op.legal(forward, swapped, target) and op.legal(reverse, tile, target)
        direct = op._priced(reverse, tile, target)
        turned = op._priced(forward, swapped, target)
        assert direct is not None and turned is not None
        moved = 2 * 2560 * 1024 * jnp.dtype(jnp.bfloat16).itemsize
        assert target.memory_rate is not None and target.launch_seconds is not None
        transpose = moved / target.memory_rate + target.launch_seconds
        assert turned.seconds(1) == direct.seconds(1) + transpose


def test_cotangents_side_by_side_derive_and_pin_no_depth_split():
    """`tgmm_call`'s `beside`, a split refused by `beside.refusal` as `MosaicTgmm._legal` judges it:
    a split's runs would write partials no side-by-side output takes."""
    target = generation.gpu_target("NVIDIA H100 80GB HBM3")
    spec = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    launch, groups = grouped_matmul.MosaicTgmm(), jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed(target):
        plain = launch.bind(spec((131072, 128)), spec((131072, 256)), groups, out_dtype="float32",
                            interpret=False, dense=True)
        assert launch.derived(plain, target).splits > 1, "the shape's plain call splits its depth"
        beside = launch.bind(spec((131072, 128)), spec((131072, 128)), groups, (), None,
                             (spec((131072, 128)),), out_dtype="float32", interpret=False, dense=True)
        tile = launch.derived(beside, target)
        assert tile is not None and tile.splits == 1, tile
        # A split's tile a consumer's alone (a ping-pong's either, on a multiprocessor of its own), held
        # beside but for its split.
        alone = dataclasses.replace(tile, warpgroups=1, pingpong=False, cluster=1)
        assert launch.legal(beside, alone, target), alone
        assert not launch.legal(beside, dataclasses.replace(alone, splits=2), target)
    # A GH200's Qwen3.5-4B key kernel gradient (12,288 rows, 2560 x 1024): its pair tile's last wave short,
    # balanced, its swapped tile (`MosaicTgmm._swapped`, nvjet's 128 x 160 over the 1024 x 2560 swapped, one
    # wave, its cotangent in parts) weighed beside it and priced below it; refused on the call, another; a
    # grouped call swaps none, its swapped pin refused, not raised.

    gh200 = generation.gpu_target("NVIDIA GH200 480GB")
    with refusals.scope(), generation.assumed(gh200):
        key = launch.bind(spec((12288, 2560)), spec((12288, 1024)), groups, out_dtype="float32",
                          interpret=False, dense=True)
        swapped = launch.derived(key, gh200)
        assert swapped is not None and swapped.swapped, swapped
        unswapped = dataclasses.replace(swapped, swapped=False)
        family = pricing.family_of(unswapped, jnp.bfloat16, gh200)
        assert allocations.parts_staged(family, unswapped, jnp.bfloat16, plain=True) is not None, swapped
        refusals.refuse_launch(launch, key, swapped, {launch.KERNEL})
        assert launch.derived(key, gh200) not in (None, swapped)
        four = jax.ShapeDtypeStruct((4,), jnp.int32)
        grouped = launch.bind(spec((12288, 2560)), spec((12288, 1024)), four, out_dtype="float32",
                              interpret=False)
        pin = launch.completed(grouped, dataclasses.replace(swapped, staging=None))
        assert not launch.pinnable(grouped, pin)


@pytest.mark.parametrize(("rows", "runs", "stated"), [(8192, 4, 64), (8192, 2, 128), (8192, 3, None),
                                                      (8000, 4, None), (512, 4, None)])
def test_a_dense_kernel_gradients_split_states_its_alike_runs_steps(rows, runs, stated):
    """`mosaic_tgmm.tgmm_stated` (`whole_steps`): trips known where the rows' steps divide into the runs
    alike, each at least the tile's stages (its ring whole, as its planner sizes it); else traced."""
    tile = tiling.Tiles(128, 128, 32, 5, 1, warpgroups=1, cluster=1, family="mma.sync", programs=2)
    assert mosaic_tgmm.tgmm_stated(None, tile, rows, runs, dense=False, whole_steps=True, tailed=False,
                                  gather=None) == stated



@pytest.mark.parametrize(("width", "prologued"), [(2048, False), (64, True)])
def test_a_kernel_gradients_prologue_forms_its_rows_once(width, prologued):
    """`gemm_route._prologue_launch`: a kernel gradient whose rows a prologue forms (a gated MLP's down
    projection, its SwiGLU of the gate's and up's products; a mixture's, whose input gradient forms no
    operand beside its cotangents) takes the prologue on an H100's launch where its tile is the gradient's
    one column tile; a gradient of more forms the rows once in XLA and multiplies them on the plain launch
    (an H100's prologued 2048-column one ran 1752 us, the plain one 1079)."""
    from dew.nn.kernels.gemm_route import _prologue_launch

    def gated(gate, up):
        return jax.nn.silu(gate) * up

    rows, depth = 1024, 512
    gate, up, cotangent = (jnp.zeros(shape, jnp.bfloat16) for shape in ((rows, depth), (rows, depth),
                                                                         (rows, width)))
    options = {'interpret_on_cpu': False, 'precision': None, 'gather': None}
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        kept = _prologue_launch(gate, cotangent, None, gated, (up,), (('rows', 'depth'),), jnp.bfloat16,
                                options)
    assert kept == ("mosaic" if prologued else None)


@INTERPRETS
@pytest.mark.parametrize("grouped", [False, True])
def test_a_blackwells_kernel_gradient_forms_its_normed_rows_in_its_rewriting_role_holds_check_1(grouped):
    """`gemm.gemm_t` of rows through an RMS norm's apply (a `[rows]` mean square, a `[depth]` weight) on an
    sm100's launch interpreted, dense and grouped: tcgen05's rewriting role forms each step's rows
    (`mosaic_tgmm._role_prologue`: the weight loaded once a tile, the mean squares read at each step's
    rows), the gradient on par with the normed rows' (check 1) against float64."""
    sizes_of = (0, 70, 1, 129, 56, 0) if grouped else (256,)
    sizes = jnp.asarray(sizes_of, jnp.int32) if grouped else None
    rows, depth, width = sum(sizes_of), 128, 128

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(rows, depth)), jnp.bfloat16),
                jnp.asarray(rng.uniform(0.5, 2.0, size=(rows,)), jnp.float32),
                jnp.asarray(rng.normal(size=(depth,)), jnp.float32),
                jnp.asarray(rng.normal(size=(rows, width)), jnp.bfloat16))

    def dew(x, mean_square, weight, cotangent):
        prologue = Hook(normed, (Side(mean_square, ("rows",)), Side(weight, ("depth",))))
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm_t(x, cotangent, sizes, prologue=prologue, out_dtype=jnp.float32,
                               interpret_on_cpu=True)

    def plain(x, mean_square, weight, cotangent, wide=jnp.float32):
        formed = (x.astype(wide) * jax.lax.rsqrt(mean_square.astype(wide))[:, None]
                  * weight.astype(wide)[None, :]).astype(x.dtype).astype(wide)
        ends = np.cumsum(sizes_of)
        return jnp.stack([formed[end - size:end].T @ cotangent[end - size:end].astype(wide)
                          for size, end in zip(sizes_of, ends, strict=True)])

    with generation.assumed("sm100"):
        with tuning.seen() as launched:
            jax.eval_shape(dew, *draw(0))
        assert any(isinstance(each.op, grouped_matmul.MosaicTgmm)
                   and each.arguments.arguments["hooks"].prologue is not None for each in launched), launched
        assert_as_exact(dew, jax.jit(plain), draw, "an sm100's normed kernel gradient", seeds=8,
                        truth_fn=functools.partial(plain, wide=jnp.float64))
