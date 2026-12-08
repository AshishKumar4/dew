"""The GEMM template's kernel gradient (`mosaic_tgmm.tgmm`, dW = x^T dy) on each instruction family,
interpreted on the CPU: a dense call's stages read as loaded, and an exactly summed gradient's depth split."""


import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from jax.sharding import Mesh

from dew.nn.kernels import generation, grouped_launch
from dew.nn.kernels.templates.gemm import allocations, mosaic_tgmm, pricing, tiling

pytestmark = pytest.mark.kernel


@INTERPRETS
@pytest.mark.parametrize("rows", [229, 256])
def test_a_dense_kernel_gradient_of_two_consumers_rotates_its_ring_and_sums_every_row(rows):
    """A dense kernel gradient on an A100 at two consumers over three slots, interpreted: its steps stated
    to its walk (`_tgmm_scheduled`'s `dense_steps`), so the walk rotates its ring (`_Walk.rotates`), and
    its product over small integers is exact at 229 rows (eight 32-row steps, not a rotation's multiple,
    the last step's 5 rows its group's alone: the stated bounds' zeroing past them) and at 256 (eight
    whole steps, nothing zeroed)."""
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
    """A dense kernel gradient on an A100 at two consumers over three slots whose prologue scales its rows'
    stage by a depth vector, lowered on any host at 229 rows (its last step partial, its rows past them
    zeroed) and 256 (every step whole, nothing zeroed): its stated rows a static of its launch, so its steps'
    bounds are constants of its kernel, not a captured scalar it reads as a buffer."""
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
def test_a_hopper_kernel_gradient_wider_than_its_swizzle_stages_its_cotangent_in_parts():
    """A dense kernel gradient on an H100's bundle at 128 x 160 (a cotangent block's rows 320 bytes, no whole
    number of the widest swizzle's 128) stages its cotangent's columns in parts
    (`allocations.cotangent_parts`: 128 at the widest swizzle, 32 at their own), a product and an
    accumulator a part, each stored at its own columns: interpreted over small integers, its two column
    tiles bitwise the product of the rows and the cotangent; and lowered for a GH200, its parts' products
    and stores as its kernel issues them."""
    draw = np.random.default_rng(15790)
    x = jnp.asarray(draw.integers(-3, 4, (256, 128)), jnp.bfloat16)
    dy = jnp.asarray(draw.integers(-3, 4, (256, 320)), jnp.bfloat16)
    tiles = tiling.Tiles(128, 160, 64, 2, 1, warpgroups=2, family="wgmma", staging=(32, 2))
    run = functools.partial(mosaic_tgmm.tgmm, group_sizes=jnp.asarray([256], jnp.int32), tiles=tiles,
                            out_dtype=jnp.float32, multiprocessors=2, dense=True)
    with generation.assumed("sm90"):
        family = pricing.family_of(tiles, jnp.bfloat16)
        assert allocations.cotangent_parts(family, 160, jnp.bfloat16) == (128, 32)
        dw = run(x, dy, interpret=grouped_launch.INTERPRETED)
    np.testing.assert_array_equal(np.asarray(dw)[0], np.asarray(x, np.float32).T @ np.asarray(dy, np.float32))
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(functools.partial(run, interpret=False)).trace(bf16((256, 128)), bf16((256, 320))).lower(
            lowering_platforms=("cuda",))


@INTERPRETS
def test_a_hopper_dense_kernel_gradient_whose_waves_idle_runs_swapped():
    """A GH200's Qwen3.5-4B key kernel gradient (12,288 rows, 2560 x 1024: unswapped 128 x 128 walks 160
    tiles over 132 multiprocessors, its last wave short) derives its swapped tile (`MosaicTgmm._swapped`,
    `(dy.T x).T`) at a width of its cotangent's parts (`mosaic_tgmm.staged_parts`: nvjet's 128 x 160 over
    the 1024 x 2560 swapped, one wave), and past that tile refused on the call as bound (a compile's
    refusal, recorded under it) another; a grouped call swaps none, its swapped pin refused, not raised; and
    a swapped tile's launch on an H100's bundle, interpreted over small integers, is the plain kernel
    gradient bitwise, and lowers for a GH200."""
    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels.templates import report

    launch, groups = grouped_matmul.MosaicTgmm(), jax.ShapeDtypeStruct((1,), jnp.int32)
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    target = generation.gpu_target("NVIDIA GH200 480GB")
    with report.refusals(), generation.assumed(target):
        key = launch.bind(bf16((12288, 2560)), bf16((12288, 1024)), groups, out_dtype="float32",
                          interpret=False, dense=True)
        tile = launch.derived(key, target)
        assert tile is not None and tile.swapped, tile
        unswapped = dataclasses.replace(tile, swapped=False)
        family = pricing.family_of(unswapped, jnp.bfloat16, target)
        assert mosaic_tgmm.staged_parts(family, unswapped, jnp.bfloat16, plain=True) is not None, tile
        report.refuse_launch(launch, key, tile, {launch.KERNEL})
        stepped = launch.derived(key, target)
        assert stepped is not None and stepped != tile, stepped
        four = jax.ShapeDtypeStruct((4,), jnp.int32)
        grouped = launch.bind(bf16((12288, 2560)), bf16((12288, 1024)), four, out_dtype="float32",
                              interpret=False)
        default_staging = dataclasses.replace(tile, staging=None)
        assert not launch.pinnable(grouped, launch.completed(grouped, default_staging))
    draw = np.random.default_rng(15790)
    x = jnp.asarray(draw.integers(-3, 4, (256, 320)), jnp.bfloat16)
    dy = jnp.asarray(draw.integers(-3, 4, (256, 256)), jnp.bfloat16)
    sizes = jnp.asarray([256], jnp.int32)
    config = tiling.Tiles(128, 160, 64, 2, 1, warpgroups=2, family="wgmma", staging=(32, 2), swapped=True)
    swapped = launch.replace(config=config)
    with generation.assumed("sm90"):
        dw = swapped(x, dy, sizes, out_dtype="float32", interpret=True, dense=True)
    np.testing.assert_array_equal(np.asarray(dw)[0], np.asarray(x, np.float32).T @ np.asarray(dy, np.float32))
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    options = {"out_dtype": "float32", "interpret": False, "dense": True}
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(functools.partial(swapped, **options)).trace(
            bf16((256, 320)), bf16((256, 256)), groups).lower(lowering_platforms=("cuda",))


@INTERPRETS
def test_a_kernel_gradient_of_cotangents_side_by_side_is_each_ones_own():
    """`tgmm` over cotangents side by side (`beside`: a gated MLP's gate and up projections' kernel
    gradients, one launch reading the shared rows once) on an H100's bundle, interpreted: each output its own
    cotangent's kernel gradient, as its own launch computes it and as the product of the rows and it does,
    bitwise over small integers (every product and sum exact); a cotangent whose width is no whole column
    tile refused."""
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


def test_cotangents_side_by_side_derive_and_pin_no_depth_split():
    """A dense kernel gradient's cotangents side by side (`tgmm_call`'s `beside`) on an H100, its output a
    tile or two and its rows deep, where the plain call's derivation splits its depth: their derived tile is
    unsplit and a split pin of it refused (`beside.refusal`: a split's runs would write partials no
    side-by-side output takes), as `MosaicTgmm._legal` judges the split it would run."""
    from dew.nn.kernels import grouped_matmul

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
        assert not launch.legal(beside, dataclasses.replace(tile, splits=2), target)


@pytest.mark.parametrize(("rows", "runs", "stated"), [(8192, 4, 64), (8192, 2, 128), (8192, 3, None),
                                                      (8000, 4, None), (512, 4, None)])
def test_a_dense_kernel_gradients_split_states_its_alike_runs_steps(rows, runs, stated):
    """A dense kernel gradient's split (`whole_steps`, its `runs` alike) states each run's steps to its
    schedule (`mosaic_tgmm.tgmm_stated`), its trips known, where its rows' steps divide into the runs alike
    and each run is at least the tile's stages (its ring whole, as its planner sizes it); its trips traced
    where a run would be the rest (8192 rows in 3 runs, 250 steps in 4) or shorter than the ring (512 rows
    in 4)."""
    tile = tiling.Tiles(128, 128, 32, 5, 1, warpgroups=1, cluster=1, family="mma.sync", programs=2)
    assert mosaic_tgmm.tgmm_stated(None, tile, rows, runs, dense=False, whole_steps=True, tailed=False,
                                  gather=None) == stated

