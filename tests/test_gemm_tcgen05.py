"""`mosaic_gpu.gmm`'s shared mainloop on tcgen05: `mosaic_sm100.RINGS`, the old Blackwell mainloop
folded in by template push piece 7, and its two-CTA pair `mosaic_sm100.PAIR`."""


import contextlib
import dataclasses
import functools

import fla_gdn_support as support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import assert_as_exact, assert_within_roundings
from test_gemm_template import ROW_SUMMED, biased, doubled, scaled_rows

from dew.nn.kernels import gemm, gemm_route, generation, grouped_launch, grouped_matmul, tuning
from dew.nn.kernels.templates.gemm import mosaic_gpu, mosaic_tgmm, tiling
from dew.nn.kernels.templates.gemm.hooks import ColumnLocal
from dew.nn.kernels.templates.hooks import Hook, Side

TILE = tiling.Tiles(128, 128, 64, 4, 1, family='tcgen05')
"""A legal tcgen05 tile of every product `_on_tcgen05` pins (`tuning.pinned`): a CTA's 128 rows by 128
columns, four 64-deep stages."""


TILES = (tiling.Tiles(128, 128, 64, 2, 1, family='tcgen05'),
         tiling.Tiles(128, 256, 64, 3, 2, family='tcgen05'))
"""A tile of each accumulator width, its accumulators within the 512 columns of tensor memory, its ring within
a B200's shared memory beside two outputs' staging (four stages asked past it, row 4449)."""


ONE_TURN = dataclasses.replace(TILES[1], turns=1)
"""The 256-column tile at one accumulator turn (`Tiles.turns`): its epilogue reads a tile out before the next
tile's products issue."""


def held_turns(tiles: tiling.Tiles) -> int:
    """The accumulator turns a launch at `tiles` holds: its own (`Tiles.turns`), else its bundle's."""
    from dew.nn.kernels.templates import bundles

    return tiles.turns or bundles.named(tiles.family, jnp.bfloat16, None).turns

PAIRED = tiling.Tiles(128, 128, 64, 4, 1, cluster=2, family='tcgen05.pair')
"""`mosaic_sm100.PAIR`'s tile, each CTA accumulating its 128 rows by the pair's 256 columns.
Mosaic GPU's interpreter models no collective tcgen05 product; B200 or nvgpu-lean's simulator only."""


def _on_tcgen05(*, interpret: bool) -> None:
    """The shared GEMM mainloop (`mosaic_gpu.gmm`) on tcgen05's bundle (`mosaic_sm100.RINGS`); the grouped
    kernel gradient's stages rewritten by a role of their own, a dense one's read as loaded (row 5209)."""
    sizes = jnp.asarray([128, 200, 56], jnp.int32)
    starts = np.cumsum([0, *np.asarray(sizes)])

    def ints(key, shape):
        return jax.random.randint(jax.random.key(key), shape, -1, 2).astype(jnp.bfloat16)

    x, w, dy = ints(0, (384, 256)), ints(1, (3, 256, 256)), ints(2, (384, 256))

    def grouped(lhs, matrices):
        return np.concatenate([np.asarray(lhs[starts[g]:starts[g + 1]], np.float32)
                               @ np.asarray(matrices[g], np.float32) for g in range(3)])

    def summed(lhs, rhs, sizes, **options):
        return gemm.gemm(lhs, rhs, sizes, out_dtype=jnp.bfloat16, precision="default",
                         interpret_on_cpu=interpret, **options)

    calls = {
        "grouped forward": (lambda: summed(x, w, sizes), grouped(x, w)),
        "grouped input gradient": (lambda: summed(dy, w, sizes, transpose_rhs=True),
                                   grouped(dy, jnp.swapaxes(w, 1, 2))),
        "dense forward": (lambda: summed(x, w[0], None),
                          np.asarray(x, np.float32) @ np.asarray(w[0], np.float32)),
    }
    # tcgen05's tile named for every launch (`tuning.pinned`, a pin its legality checks), the template's
    # launch named for the product.
    pinned = {grouped_matmul.MosaicGmm: TILE, grouped_matmul.MosaicTgmm: TILE}
    with generation.chosen(grouped_matmul="mosaic"), tuning.pinned(pinned):
        for name, (call, expected) in calls.items():
            np.testing.assert_array_equal(np.asarray(jax.jit(call)(), np.float32), expected, err_msg=name)
        got = np.asarray(jax.jit(lambda: gemm.gemm_t(x, dy, sizes, out_dtype=jnp.float32, precision="default",
                                                     interpret_on_cpu=interpret))())
        expected = np.stack([np.asarray(x[starts[g]:starts[g + 1]], np.float32).T
                             @ np.asarray(dy[starts[g]:starts[g + 1]], np.float32) for g in range(3)])
        np.testing.assert_array_equal(got, expected, err_msg="kernel gradient")
        # 256 rows: every sum at most 256, which a bf16 output holds exactly.
        rows = 256
        for out_dtype in (jnp.bfloat16, jnp.float32):
            got = np.asarray(jax.jit(lambda out_dtype=out_dtype: gemm.gemm_t(
                x[:rows], dy[:rows], None, out_dtype=out_dtype, precision="default",
                interpret_on_cpu=interpret)[0])(), np.float32)
            expected = np.asarray(x[:rows], np.float32).T @ np.asarray(dy[:rows], np.float32)
            np.testing.assert_array_equal(got, expected, err_msg=f"dense kernel gradient into {out_dtype}")
    # Matrices side by side on the pair: each step's block its column tile's own matrix's (`beside`).
    rows = jnp.concatenate([x, x[:128]])
    matrices = (ints(3, (256, 512)), ints(4, (256, 256)), ints(5, (256, 256)))
    with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: PAIRED}):
        outs = jax.jit(lambda: summed(rows, matrices[0], None, beside=matrices[1:]))()
    for out, matrix in zip(outs, matrices, strict=True):
        np.testing.assert_array_equal(np.asarray(out, np.float32),
                                      np.asarray(rows, np.float32) @ np.asarray(matrix, np.float32),
                                      err_msg=f"side by side on the pair, {matrix.shape[1]} columns")


TAIL_TILE = tiling.Tiles(128, 256, 64, 3, 2, family='tcgen05')
"""A tcgen05 tile of two of tensor memory's chunks (128 columns each) a tile, whose balanced tail its
programs fix up a chunk at a time (`Tcgen05Rings.moved_partials`)."""


def _tail_product(generation_name: str, rows: int, depth: int, width: int, programs: int | None = None,
                  tail=None):
    """A dense bf16 forward at `TAIL_TILE` on `generation_name` and its abstract operands, its last wave
    balanced as `tail` states or as `pricing.dense_tail` prices it over `programs` multiprocessors."""
    from dew.nn.kernels.templates.gemm import pricing

    with generation.assumed(generation_name):
        target = generation.gpu_target()
        programs = programs or target.multiprocessors
        if tail is None:
            quote = pricing.dense_tail(TAIL_TILE, jnp.bfloat16, (rows, depth, width), (2, 2), target,
                                       programs, stored=2, plain=True)
            assert quote is not None, (generation_name, rows, depth, width)
            tail = quote.tail

    def product(x, w, interpret=False):
        with generation.assumed(generation_name):
            return mosaic_gpu.gmm(x, w, jnp.asarray([rows], jnp.int32), tiles=TAIL_TILE, transpose_rhs=False,
                                  out_dtype=jnp.float32, multiprocessors=programs, interpret=interpret,
                                  dense=True, balanced=tail)

    return product, (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                     jax.ShapeDtypeStruct((1, depth, width), jnp.bfloat16))


def _claimed_product(rows: int, depth: int, width: int):
    """A dense bf16 forward at `TAIL_TILE` claimed (`Tiles.claimed`, a program a tile, each claimed as the
    launch runs by its issuing warpgroup, `mosaic_sm100.CLAIMING`) on a B200, and its abstract operands."""
    tiles = dataclasses.replace(TAIL_TILE, claimed=True)

    def product(x, w, interpret=False):
        with generation.assumed("sm100"):
            return mosaic_gpu.gmm(x, w, jnp.asarray([rows], jnp.int32), tiles=tiles, transpose_rhs=False,
                                  out_dtype=jnp.float32, interpret=interpret, dense=True,
                                  multiprocessors=generation.gpu_target().multiprocessors)

    return product, (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                     jax.ShapeDtypeStruct((1, depth, width), jnp.bfloat16))


def a_claimed_dense_product_stores_each_tile_its_programs_claim_on_a_b200():
    """On a B200 (a GPU flow's cell, `test_gpu_gemm`), a dense product whose programs claim its tiles as they
    run (`Tiles.claimed`: a program a tile, its issuing warpgroup claiming the next from the cluster launch
    control) loads, multiplies and stores each tile as the static walk does: 512 tiles of distinct sums over
    148 multiprocessors, each checked bitwise against the whole product (lowering the scheduler alone runs
    none of that path)."""
    rows, depth, width = 4096, 512, 4096
    product, _ = _claimed_product(rows, depth, width)
    x, w = (jax.random.randint(jax.random.key(key), shape, -1, 2).astype(jnp.bfloat16)
            for key, shape in ((0, (rows, depth)), (1, (1, depth, width))))
    got = jax.jit(product)(x, w)
    expected = np.asarray(x, np.float32) @ np.asarray(w[0], np.float32)
    np.testing.assert_array_equal(np.asarray(got, np.float32).reshape(expected.shape), expected)


@INTERPRETS
@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_dense_product_on_tcgen05_fixes_its_balanced_tail_up_in_tensor_memory(generation_name):
    """`Tcgen05Rings.moved_partials`: partials leave tensor memory a chunk at a time, the last arriver
    reading back chunk by chunk; a chunk merged at another's columns, or one left out, would differ."""
    from dew.nn.kernels.templates import tail

    balanced = tail.Tail(waves=1, iterations=8, partitions=3, steps=8)
    product, _ = _tail_product(generation_name, 256, 512, 512, programs=3, tail=balanced)
    x, w = (jax.random.randint(jax.random.key(key), shape, -1, 2).astype(jnp.bfloat16)
            for key, shape in ((0, (256, 512)), (1, (1, 512, 512))))
    got = jax.jit(functools.partial(product, interpret=grouped_launch.INTERPRETED))(x, w)
    expected = np.asarray(x, np.float32) @ np.asarray(w[0], np.float32)
    np.testing.assert_array_equal(np.asarray(got, np.float32).reshape(expected.shape), expected)


@INTERPRETS
@pytest.mark.parametrize(("generation_name", "tiles"), [
    ("sm90", tiling.Tiles(64, 64, 64, 2, 1, family="wgmma")),
    ("sm90", tiling.Tiles(128, 64, 64, 2, 1, family="wgmma")),
    ("sm100", tiling.Tiles(128, 64, 64, 2, 1, family="tcgen05")),
    ("sm100", tiling.Tiles(64, 64, 64, 2, 1, family="tcgen05.64"))],
    ids=["wgmma-64", "wgmma-128", "tcgen05-128", "tcgen05-64"])
def test_a_grouped_decodes_tiles_read_their_groups_live_rows_and_compute_every_group(generation_name, tiles):
    """Row 17329: a decode step's skinny groups (1, 0, 3, 16, 0, 5, 9 and 0 rows, two rows past them all)
    on a grouped launch whose tiles read their group's live rows alone (`mosaic_gpu.reads_live_rows`: the
    least rung of whole 8-row tiles holding them, `rings.live_rungs`), each slot's other rows whatever it
    last held, one CTA's 64-row tcgen05 tiles among them (`mosaic_sm100.RINGS_64`: half-lane tensor memory
    read out whole): each group's rows times its matrix as numpy's, the rows past every group zero.
    Integers, so every product and sum is exact."""
    sizes = (1, 0, 3, 16, 0, 5, 9, 0)
    rows = sum(sizes) + 2
    rng = np.random.default_rng(41)
    x = jnp.asarray(rng.integers(-3, 4, size=(rows, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-3, 4, size=(len(sizes), 128, 64)), jnp.bfloat16)
    product = functools.partial(mosaic_gpu.gmm, tiles=tiles, transpose_rhs=False, out_dtype=jnp.float32,
                                multiprocessors=2, interpret=grouped_launch.INTERPRETED)
    with generation.assumed(generation_name):
        got = jax.jit(product)(x, w, jnp.asarray(sizes, jnp.int32))
    expected = np.zeros((rows, 64))
    for group, (end, size) in enumerate(zip(np.cumsum(sizes), sizes, strict=True)):
        held = np.asarray(x, np.float64)[end - size:end]
        expected[end - size:end] = held @ np.asarray(w[group], np.float64)
    np.testing.assert_array_equal(np.asarray(got, np.float64), expected)


def test_a_64_row_tcgen05_tile_is_at_most_one_product_wide_however_it_is_stated():
    """Row 17329 review: one CTA's 64-row tcgen05 tile issues its whole tile as one product
    (`mosaic_sm100.Tcgen05Rings64.holds_columns`), at most tcgen05's 256 columns (Mosaic GPU lowers none
    wider but 512; a B200's 64 x 384 tile did not lower): no 64 x 384 tile is made, so neither a derivation,
    a pin, a stored pick nor a direct product or gradient takes one; a decode step's grouped launch on a B200
    takes a pin of a 64 x 256 one."""
    experts, depth, width = 8, 256, 768
    sizes = np.full((experts,), 2, np.int32)
    shapes = (jax.ShapeDtypeStruct((2 * experts, depth), jnp.bfloat16),
              jax.ShapeDtypeStruct((experts, depth, width), jnp.bfloat16))
    with pytest.raises(ValueError):
        tiling.Tiles(64, 384, 64, 2, 1, family="tcgen05.64")
    with generation.assumed("sm100"):
        with tuning.seen() as seen:
            jax.eval_shape(lambda x, w: gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16), *shapes)
        [launch] = [each for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)]
        pinned = launch.op.completed(launch.arguments, tiling.Tiles(64, 256, 64, 2, 1, family="tcgen05.64"))
        assert launch.op.pinnable(launch.arguments, pinned), pinned


@COMPILES_ON_CPU
@pytest.mark.parametrize(("depth", "width", "transpose_rhs"), [(144, 192, False), (256, 144, False),
                                                              (144, 256, True)],
                         ids=["depth", "width", "depth of a matrix lying width by depth"])
def test_a_64_row_tcgen05_tile_an_extent_no_tile_divides_compiles_padded_where_its_matrix_stages_narrower(
        depth, width, transpose_rhs):
    """Row 17329 review: a B200 decode step's grouped product on one CTA's 64 x 64 tcgen05 tile, whose
    blocks stage at its products' halves' swizzle (`halves_swizzle`: 64 bytes, narrower than the widest),
    both operands' at one: the matrix's copy two tiles wide and the rows' block's a step two tiles deep, or
    a matrix lying `[width, depth]` (`transpose_rhs`, a frontier step's reverse) its step two tiles deep too:
    a partial last step or column tile no copy's untiled view takes, so the launch pads the extent its tile
    does not divide (`partial_runs`), a 144-deep product's or a 144-wide one's. Its kernel compiles within
    the B200's resources, where it ran the last one partial and did not lower ("a multiple of its tiling
    32, but got 144")."""
    from test_kernel_configs import _compile_tiles

    sizes = np.full((2,), 8, np.int32)
    shapes = (jax.ShapeDtypeStruct((16, depth), jnp.bfloat16),
              jax.ShapeDtypeStruct((2, width, depth) if transpose_rhs else (2, depth, width), jnp.bfloat16))
    with generation.assumed("sm100"), tuning.seen() as seen:
        jax.eval_shape(lambda x, w: gemm.gemm(x, w, sizes, transpose_rhs=transpose_rhs,
                                              out_dtype=jnp.bfloat16), *shapes)
    [launch] = [each for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)]
    columns = (64, width) if width == 192 else (64,)
    _compile_tiles("sm100", launch.op, launch.arguments,
                   [(f"{depth} deep, {width} wide at 64 x {n}",
                     tiling.Tiles(64, n, 64, 2, 1, family="tcgen05.64")) for n in columns])


def _nvfp4_chain_up(*, declared: bool = True):
    from test_gemm_nvfp4_chain import _finished_up_projection

    return _finished_up_projection(declared=declared)


def _mx_gradient():
    """A mixture of experts' MXFP8 grouped kernel gradient (`gemm.block_scaled_gradient`, Qwen3-30B-A3B's
    expert up over 8192 tokens in eight groups) and its abstract operands, the template's named."""
    from dew.nn.kernels import formats

    def gradient(x, dy):
        quantized = (formats.MxFp8.quantized(each, transpose=True) for each in (x, dy))
        with generation.chosen(mxfp8="mosaic"):
            return gemm.block_scaled_gradient(*quantized, jnp.full((8,), 8, jnp.int32), gemm.MXFP8)

    return gradient, (jax.ShapeDtypeStruct((8192, 2048), jnp.bfloat16),
                      jax.ShapeDtypeStruct((8192, 768), jnp.bfloat16))


def _column_local_gradient(depth: int = 2048, width: int = 2048):
    """A dense kernel gradient (8192 rows of `depth` by `width`) through a column-local momentum update (a
    momentum tile, decay and scale columns, a depth row's scale, `test_gemm_template._momentum`) at a
    three-stage tile staged 32 columns wide: its finish reads tensor memory out 32 columns at a time, each
    side tile's same columns beside it, the read-out its pricing plans (row 17765). At the default
    precision, as a step asks a bf16 gradient: the suite's highest would promote its sums a window at a
    time (`Tcgen05Rings._promoted`), a mainloop's read of its own chunks."""
    from test_gemm_template import _momentum

    tile = dataclasses.replace(TILE, stages=3, staging=(32, 2))

    def gradient(x, dy, momentum, decay, scale, rows):
        sides = (Side(momentum, ("groups", "rows", "columns")), Side(decay, ("columns",)),
                 Side(scale, ("columns",)), Side(rows, ("rows",)))
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicTgmm: tile}):
            return gemm.gemm_t(x, dy, None, out_dtype=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                               epilogue=Hook(ColumnLocal(_momentum), sides))

    bf16, f32 = (functools.partial(jax.ShapeDtypeStruct, dtype=dtype)
                 for dtype in (jnp.bfloat16, jnp.float32))
    return gradient, (bf16((8192, depth)), bf16((8192, width)), f32((1, depth, width)), f32((width,)),
                      f32((width,)), f32((depth,)))


def _mxfp8_pair():
    """The 4B's up projection (12,288 rows of 2560 into 9216) as an MXFP8 product at its derived tile, the
    pair's (`test_an_mxfp8_projection_derives_the_pairs_tile`): its rows' scales split between the CTAs, its
    matrix's whole in each (`mosaic_sm100.PairedScaleRing`)."""
    from dew.nn.kernels import formats

    rows, depth, width = 12288, 2560, 9216
    blocks = np.asarray([rows // 128], np.int32)  # formed on no device: a GPU tier prepare computes on none

    def product(x, w):
        with generation.chosen(mxfp8="mosaic"):
            rows_, matrix = formats.MxFp8.quantized(x), formats.MxFp8.quantized(w[None], transpose=True)
            return gemm.mxfp8_product(rows_, matrix, blocks, out_dtype=jnp.bfloat16)

    return product, (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                     jax.ShapeDtypeStruct((depth, width), jnp.bfloat16))


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_an_mxfp8_projection_derives_the_pairs_tile(generation_name):
    """A pair's block-scaled call holds a tile (`derivation._derived_columns`' narrower widths: at 128 columns
    a CTA its accumulator turns fill tensor memory before the scale rings), so the derivation, which tries the
    pair first where the rows hold its two row tiles (`derivation.paired_first`), takes it for the 4B's MXFP8
    up projection where one CTA's tile ran before (row 16506): a pair's tile, legal for the call."""
    from dew.nn.kernels import grouped_quantized
    from dew.nn.kernels.templates.gemm import pricing

    product, shapes = _mxfp8_pair()
    with generation.assumed(generation_name), tuning.seen() as launched:
        jax.make_jaxpr(product)(*shapes)
        [(op, config, arguments)] = [(each.op, each.config, each.arguments) for each in launched
                                     if isinstance(each.op, grouped_quantized.MosaicMxGmm)]
        assert isinstance(config, tiling.Tiles), config
        family = pricing.family_of(config, jnp.float8_e4m3fn)
        assert family.pairs_product, config
        assert op.legal(arguments, config, generation.gpu_target()), config
        # Its matrix's scales two tiles of rows a step: a step a slot, one tcgen05.cp a step (row 16429).
        assert family.scale_spans.b_scales == 1, (config, family.scale_spans)
        walk = op._priced(arguments, config, generation.gpu_target())
        assert walk is not None
        entries = sum(shape.size for shape in shapes)
        assert walk.operand_bytes == entries + entries // 32


def test_an_mxfp8_projection_on_a_b200_derives_the_pairs_256_column_tile_at_one_turn():
    """The 4B's MXFP8 up projection on sm100 derives the pair's widest tile at one accumulator turn: each CTA
    128 of a 256-column product (CUTLASS's block-scaled 256-wide tile, one accumulator stage), its matrix's
    scales a slot of two tiles of rows that its tensor memory slices whole (`stream_tensor_columns`), where a
    slot of them was refused and the pair ran 64 columns a CTA (a B200's products 2.5x CUTLASS's time); its
    walk priced below the family's two turns at 128 columns (`derivation._fewer_turns`)."""
    from dew.nn.kernels import grouped_quantized
    from dew.nn.kernels.templates.gemm import pricing

    product, shapes = _mxfp8_pair()
    with generation.assumed("sm100"), tuning.seen() as launched:
        jax.make_jaxpr(product)(*shapes)
        [config] = [each.config for each in launched if isinstance(each.op, grouped_quantized.MosaicMxGmm)]
        assert isinstance(config, tiling.Tiles), config
        family = pricing.family_of(config, jnp.float8_e4m3fn)
    assert (pricing.tile_columns(config, family), config.turns) == (256, 1), config


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_an_mxfp8_projection_derives_its_scale_rings_a_span_of_steps_a_slot(generation_name):
    """Row 16429: the 4B's MXFP8 up projection (2560 deep, twenty 128-deep steps) derives a tile whose rows'
    scale ring holds a span of steps a slot (`Tiles.scale_span`, `MosaicMxGmm._spanned`: one copy a span
    where a step's was two a step beside the operands'), a span of its steps at the ring's depth as derived
    at a step a slot, the launch legal at it."""
    from dew.nn.kernels import grouped_quantized
    from dew.nn.kernels.templates import resources
    from dew.nn.kernels.templates.gemm import pricing

    product, shapes = _mxfp8_pair()
    with generation.assumed(generation_name), tuning.seen() as launched:
        jax.make_jaxpr(product)(*shapes)
        [(op, config, arguments)] = [(each.op, each.config, each.arguments) for each in launched
                                     if isinstance(each.op, grouped_quantized.MosaicMxGmm)]
        target = generation.gpu_target()
        assert isinstance(config, tiling.Tiles), config
        assert config.scale_span > 1 and 2560 // config.block_k % config.scale_span == 0, config
        assert op.legal(arguments, config, target), config
        stepped = dataclasses.replace(config, scale_span=1)
        [planned] = resources.plan([op.launch_of(arguments, stepped, target)],
                                   pricing.family_of(stepped, jnp.float8_e4m3fn), target,
                                   programs=stepped.programs)
        assert planned.stages <= config.stages, (planned, config)


def _mx_kernel_gradient(held=None, *, dense: bool = False):
    """An MXFP8 kernel gradient (`MosaicMxTgmm`) of its rows and cotangent quantized in tiles, its groups'
    sizes the call's traced ones or `held` (host constants the call states), as a function of the rows, the
    cotangent and the traced sizes."""
    from dew.nn.kernels import formats, grouped_quantized

    def gradient(x, dy, sizes):
        lhs, rhs = (formats.MxFp8.quantized(each, transpose=True, tiled=True) for each in (x, dy))
        return grouped_quantized.MosaicMxTgmm()(
            lhs.codes.T, rhs.codes.T, sizes if held is None else np.asarray(held, np.int32),
            out_dtype="float32", interpret=False, dense=dense, mx_scales=(lhs.scales, rhs.scales))

    return gradient


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
@pytest.mark.parametrize("groups", [1, 16, 48], ids=["dense", "grouped", "short-walks"])
def test_an_mxfp8_kernel_gradient_derives_its_scale_rings_a_span_of_its_walks_steps(generation_name, groups):
    """Row 16429: the 4B's up projection's MXFP8 kernel gradient (12,288 rows into 2560 by 9216) derives a
    tile whose scale rings hold the span of its walks' steps a slot its copies take least time at
    (`MosaicMxTgmm._spanned`, `_span_seconds`), the launch legal at it: as a dense call, a whole divisor of
    the 96 128-row steps every tile walks; as 16 or 48 groups whose sizes it reads as it runs, each walk's
    slots its own (`mosaic.ScaleSpans.ragged`), more than one step, its copies at most
    `(96 + groups (span - 1)) // span` boxes (`SpanWalks.boxes`): 48 groups of two steps copy at most 72 at
    a span of two, where a copy more a walk priced 96, as many as a step a box, and took none (row
    17456)."""
    from dew.nn.kernels import grouped_quantized

    rows, depth, width = 12288, 2560, 9216
    steps = rows // 128

    with generation.assumed(generation_name), tuning.seen() as launched:
        shapes = ((rows, depth), (rows, width))
        jax.make_jaxpr(_mx_kernel_gradient(dense=groups == 1))(
            *(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes),
            jax.ShapeDtypeStruct((groups,), jnp.int32))
        [(op, config, arguments)] = [(each.op, each.config, each.arguments) for each in launched
                                     if isinstance(each.op, grouped_quantized.MosaicMxTgmm)]
        assert isinstance(config, tiling.Tiles), config
        assert 1 < config.scale_span <= steps and (groups > 1 or steps % config.scale_span == 0), config
        assert op.legal(arguments, config, generation.gpu_target()), config
        walk = op._priced(arguments, config, generation.gpu_target())
        assert walk is not None
        entries = rows * (depth + width)
        assert walk.operand_bytes == entries + entries // 32


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
@pytest.mark.parametrize("held", [(256, 256), (384, 384), (512, 0, 1024), (128, 0, 384)],
                         ids=["walks of two steps", "walks of three steps", "uneven, one empty", "skewed"])
def test_an_mx_kernel_gradient_of_stated_groups_derives_a_tile_legal_for_their_walks(generation_name, held):
    """Rows 16429, 17457: an MXFP8 kernel gradient at the 4B's up projection's widths whose groups' sizes the
    call states (host constants, which its span's candidates and its price read, `MosaicTgmm._stated_walks`,
    each walk's scale slots its own, `mosaic.ScaleSpans.ragged`) derives a tile legal for the call as bound,
    whichever legal span it takes (its gradient bitwise the decoded product's at its derived tile:
    `test_gemm_mxfp8`'s stated walks)."""
    from dew.nn.kernels import grouped_quantized

    # Leave the final two blocks of the buffer unrouted.
    rows, depth, width = sum(held) + 256, 2560, 9216
    with generation.assumed(generation_name), tuning.seen() as launched:
        jax.make_jaxpr(_mx_kernel_gradient(held))(jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                                                  jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
                                                  jax.ShapeDtypeStruct((len(held),), jnp.int32))
        [(op, config, arguments)] = [(each.op, each.config, each.arguments) for each in launched
                                     if isinstance(each.op, grouped_quantized.MosaicMxTgmm)]
        assert isinstance(config, tiling.Tiles), config
        target = generation.gpu_target()
        assert op.legal(arguments, config, target), config
        walk = op._priced(arguments, config, target)
        assert walk is not None
        assert walk.stores * sum(size > 0 for size in held) == walk.output * len(held)
        assert walk.steps == max(held) // config.block_k
        entries = sum(held) * (depth + width)
        assert walk.operand_bytes == entries + entries // 32
        # Replay the launch's longest-first order. Odd rounds visit their programs in
        # reverse, including a short last round. Every empty group's tile still stores.
        per_group = walk.stores // len(held)
        work = np.repeat(sorted(held, reverse=True), per_group) // config.block_k
        totals = np.zeros(walk.wave, np.int64)
        for turn, start in enumerate(range(0, work.size, walk.wave)):
            runs = work[start:start + walk.wave]
            totals[:runs.size] += runs[::-1] if turn % 2 else runs
        assert walk.busiest(1) == totals.reshape(-1, walk.multiprocessors).sum(0).max()


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_kernel_gradients_alike_in_shape_derive_their_own_sizes_tiles_in_either_order(generation_name):
    """Row 16429 review: three MXFP8 kernel gradients alike in shape, their two groups' sizes traced or stated
    as [384, 384] or [256, 512] (host constants, whose walks its span's candidates read,
    `MosaicTgmm._stated_walks`), each its own derivations (`refusals.derivation_inputs`: a stated size keyed
    by its values, a traced one by its shape), so each derives in either order, cold or warm, the tile it
    derives alone, no derivation held for one another's, whichever legal tile each takes."""
    from dew.nn.kernels import grouped_quantized, verdict_store
    from dew.nn.kernels.templates import base

    rows, depth, width = 768, 2560, 9216
    calls = (None, (384, 384), (256, 512))
    grown = {}

    def config_of(held):
        held_before = len(base._DERIVED)
        with tuning.seen() as launched:
            jax.make_jaxpr(_mx_kernel_gradient(held))(jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                                                      jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
                                                      jax.ShapeDtypeStruct((2,), jnp.int32))
        grown[held] = (*grown.get(held, ()), len(base._DERIVED) - held_before)
        [config] = [each.config for each in launched if isinstance(each.op, grouped_quantized.MosaicMxTgmm)]
        return config

    def cold():
        base._DERIVED.clear()
        verdict_store._RECORDS.clear()

    with generation.assumed(generation_name):
        alone = []
        for held in calls:
            cold()
            alone.append(config_of(held))
        orders = {}
        for order in (calls, calls[::-1]):
            cold()
            orders[order] = {held: config_of(held) for held in order}
    # Each call, warm after the others, derives as many configs as cold: none of theirs held for it.
    counts = {count for each in grown.values() for count in each}
    assert len(counts) == 1 and 0 not in counts, grown
    for order, found in orders.items():
        assert [found[held] for held in calls] == alone, (order, found, alone)


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
@pytest.mark.parametrize("rows", [12288, 256])
def test_a_dense_blockwise_projections_kernel_gradient_spans_its_stated_steps(generation_name, rows):
    """Row 17306: the 4B's up projection in the blockwise FP8 recipe (`projections.blockwise_fp8_projection`,
    one group of every row: its rows 128 times its blocks), differentiated on a Blackwell: its kernel
    gradient (`gemm.block_scaled_gradient`, Blackwell's MX form) is a dense call to the planner and the
    launch alike (`dense`), its scale rings a whole divisor of its 96 stated steps a slot; at 256 rows, its
    two stated steps one box (row 16429 review: its one walk stated, no ragged tail priced past it)."""
    from dew.nn.kernels import grouped_quantized, projections

    depth, width = 2560, 9216

    def loss(x, w):
        out = projections.blockwise_fp8_projection(x, w, jnp.asarray([rows // 128], jnp.int32),
                                                   out_dtype=jnp.bfloat16)
        return jnp.sum(out.astype(jnp.float32))

    with generation.assumed(generation_name), generation.chosen(blockwise_fp8="mosaic"), \
            tuning.seen() as launched:
        jax.eval_shape(jax.grad(loss, argnums=1), jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                       jax.ShapeDtypeStruct((depth, width), jnp.bfloat16))
    [(config, arguments)] = [(each.config, each.arguments) for each in launched
                             if isinstance(each.op, grouped_quantized.MosaicMxTgmm)]
    assert arguments.arguments['dense'], arguments
    assert isinstance(config, tiling.Tiles), config
    assert config.scale_span > 1 and rows // config.block_k % config.scale_span == 0, config


def _exactly_summed():
    """The 4B's up projection (12,288 rows of 2560 into 9216) summed exactly: an fp32 output above the default
    precision (`product.declared`'s exact sums, each depth step's partial promoted apart, a running sum
    in tensor memory beside the accumulator turns)."""
    def product(x, w):
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm(x, w, None, out_dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST)

    return product, (jax.ShapeDtypeStruct((12288, 2560), jnp.bfloat16),
                     jax.ShapeDtypeStruct((2560, 9216), jnp.bfloat16))


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_an_exactly_summed_product_takes_a_ctas_widest_tile_at_one_accumulator_turn(generation_name):
    """An exactly summed product on a Blackwell (`_exactly_summed`): one CTA's tile 256 columns wide at one
    accumulator turn (`Tiles.turns`), where two turns and their running sums of 256 columns outgrow tensor
    memory and the 128-column tile at two reads its operands twice as often a product; its walk prices the
    one turn's epilogue, which holds its products, below those reads. A bf16 product's pair, at its widest at
    two turns, keeps them."""
    from dew.nn.kernels.templates.gemm import pricing

    product, shapes = _exactly_summed()

    def bare(x, w):
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16)

    with generation.assumed(generation_name), tuning.seen() as launched:
        jax.make_jaxpr(product)(*shapes)
        [(op, config, arguments)] = [(each.op, each.config, each.arguments) for each in launched
                                     if type(each.op) is grouped_matmul.MosaicGmm]
        assert isinstance(config, tiling.Tiles), config
        family = pricing.family_of(config, jnp.bfloat16)
        assert (config.block_n, config.cluster, config.turns, family.turns) == (256, 1, 1, 1), config
        assert op.legal(arguments, config, generation.gpu_target()), config
        launched.clear()
        jax.make_jaxpr(bare)(*shapes)
        plain = [each.config for each in launched if type(each.op) is grouped_matmul.MosaicGmm
                 and isinstance(each.config, tiling.Tiles)]
        assert plain and all(each.turns is None for each in plain), plain


@INTERPRETS
def test_a_product_at_one_accumulator_turn_is_its_two_turn_tiles_product():
    """The shared mainloop at one tcgen05 CTA's 256-column tile at one accumulator turn (`ONE_TURN`: its
    epilogue reads a tile out before the next tile's products issue), interpreted as a B200's over grouped
    rows, plain and reading a bias and a row scale beside its accumulators (side tiles its epilogue copies
    and awaits): bitwise the same tile's at two turns."""
    inputs = _draw(0)
    with generation.assumed("sm100"):
        for case in ("plain", "bias", "row scale"):
            one, two = (jax.jit(_epilogued(case, tiles, interpret=True))(*inputs)
                        for tiles in (ONE_TURN, TILES[1]))
            for got, want in zip(one, two, strict=True):
                np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def _rounded_gated(tile):
    from test_gemm_paired import swiglu

    return _gated_product(tile, ColumnLocal(swiglu))


def _streams_mean(*parts):
    """A hyper-connection's read of its four streams (`wide.Narrowed`'s `combine`): each stream's gate the
    sigmoid of its product (the first four parts), the read their mean of each gated stream (the last
    four, each stream's tile of its `runs` side)."""
    gates, streams = parts[:4], parts[4:]
    return functools.reduce(jnp.add, (jax.nn.sigmoid(gate) * stream.astype(jnp.float32)
                                      for gate, stream in zip(gates, streams, strict=True))) / 4


def _pulled_sides():
    """A mixture's down projection's input gradient at a step's shapes (196608 routed rows over 256 experts
    of 2048 to 512) through an epilogue of two side tiles and two outputs, its gated product's pullback's
    form (`gemm._prologue_pulled`): each side staged a read-out chunk at a time (row 16796)."""
    rows, depth, width, experts = 196608, 2048, 512, 256

    def step(dy, down, gate, up):
        sizes = jnp.full((experts,), rows // experts, jnp.int32)
        sides = tuple(Side(side, ("rows", "columns")) for side in (gate, up))
        return gemm.gemm(dy, down, sizes, transpose_rhs=True, out_dtype=jnp.bfloat16,
                         out_dtypes=(jnp.bfloat16,) * 2, epilogue=Hook(_swiglu_pulled, sides))

    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    return step, (shaped((rows, depth)), shaped((experts, width, depth)), *(shaped((rows, width)),) * 2)


@INTERPRETS
@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_grouped_products_epilogue_copies_its_side_tiles_under_its_products(generation_name):
    """A grouped product's epilogue of two side tiles and two outputs (`_pulled_sides`' pullback, 3 groups
    of 64 rows, 128 columns) interpreted as a B200's and a B300's at a one-CTA 128 x 64 tile, each side
    staged whole: tcgen05's epilogue issues its side tiles' copies before it awaits the tile's products
    (`mosaic_gpu._SideAwaits`, `persistent.PersistentWalk.finishing`), its product warp none, every tile
    its own copies awaited in its finish; both outputs XLA's program's (row 17645)."""
    rng = np.random.default_rng(17645)
    rows, depth, width = 192, 128, 128
    dy = jnp.asarray(rng.integers(-2, 3, (rows, depth)), jnp.bfloat16)
    down = jnp.asarray(rng.integers(-2, 3, (3, width, depth)) / 4, jnp.bfloat16)
    gate, up = (jnp.asarray(rng.integers(-4, 5, (rows, width)) / 4, jnp.bfloat16) for _ in range(2))
    sizes = jnp.asarray([64, 64, 64], jnp.int32)

    def summed(acc, gate, up):
        return (acc * up).astype(jnp.bfloat16), (acc + gate).astype(jnp.bfloat16)

    def product(kernel, tile):
        sides = tuple(Side(side, ("rows", "columns")) for side in (gate, up))
        with generation.chosen(grouped_matmul=kernel), tuning.pinned(
                {} if tile is None else {grouped_matmul.MosaicGmm: tile}):
            return gemm.gemm(dy, down, sizes, transpose_rhs=True, out_dtype=jnp.bfloat16,
                             out_dtypes=(jnp.bfloat16,) * 2, epilogue=Hook(summed, sides),
                             interpret_on_cpu=kernel == "mosaic")

    with generation.assumed(generation_name, interpreted=True):
        want = product("xla", None)
        got = product("mosaic", tiling.Tiles(128, 64, 64, 2, 1, family="tcgen05"))
    for found, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(expected, np.float32))


SIDE_TILES = (("rows", "columns"),) * 2
"""Two side operands of a product's output's shape, a tile each beside its accumulator's."""


def _side_summed(acc, gate, up, *scaled):
    """A two-output epilogue over two side tiles (`_pulled_sides`' form): the products times one, plus the
    other, each rounded to bf16; the first times a row's value where `scaled` holds one."""
    times = up if not scaled else up * scaled[0][:, None]
    return (acc * times).astype(jnp.bfloat16), (acc + gate).astype(jnp.bfloat16)


@INTERPRETS
@pytest.mark.parametrize("partitions", [2, 3], ids=["tail tiles one program each", "tail tiles shared"])
def test_a_tailed_products_epilogue_takes_its_side_tiles_on_every_tile_its_programs_walk(partitions):
    """A dense product's epilogue of two side tiles and two outputs at a one-CTA 128 x 64 tile over four
    programs, its last wave's two tiles balanced (`tail.Tail`: 4 steps each in `partitions` ranges),
    interpreted as a B200's: its whole wave's tiles copy their side tiles under their products, as does a
    tail tile one program walks whole (two ranges, each on the tiles' edges); a tail tile several programs
    walk (three ranges) is loaded by the program that combines it, once the others' partials are in
    (`mosaic_gpu._SideAwaits`): both outputs exact (row 17645)."""
    from dew.nn.kernels.templates import tail

    rows, depth, width = 256, 256, 192
    rng = np.random.default_rng(17645)
    x = jnp.asarray(rng.integers(-2, 3, (rows, depth)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-2, 3, (1, depth, width)) / 4, jnp.bfloat16)
    gate, up = (jnp.asarray(rng.integers(-4, 5, (rows, width)) / 4, jnp.bfloat16) for _ in range(2))
    with generation.assumed("sm100"):
        got = mosaic_gpu.gmm(x, w, jnp.asarray([rows], jnp.int32), tiles=tiling.Tiles(128, 64, 64, 3, 1,
                             family="tcgen05"), transpose_rhs=False, out_dtype=jnp.bfloat16,
                             out_dtypes=(jnp.bfloat16,) * 2, multiprocessors=4, dense=True,
                             interpret=grouped_launch.INTERPRETED, epilogue=_side_summed,
                             epilogue_operands=(gate, up), epilogue_axes=SIDE_TILES,
                             balanced=tail.Tail(waves=1, iterations=8, partitions=partitions, steps=4))
    product = jnp.asarray(np.asarray(x, np.float32) @ np.asarray(w[0], np.float32))
    for found, expected in zip(got, _side_summed(product, gate, up), strict=True):
        np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(expected, np.float32))


@INTERPRETS
@pytest.mark.parametrize("partitions", [2, 3], ids=["tail tiles one program each", "tail tiles shared"])
def test_a_tailed_kernel_gradients_epilogue_takes_its_side_tiles_on_every_tile_its_programs_walk(partitions):
    """A dense kernel gradient (`mosaic_tgmm.tgmm`, 256 rows into 256 x 192) through a momentum's update, a
    side tile of its gradient's shape, at a one-CTA 128 x 64 tile over four programs, its last wave's two
    tiles balanced (`tail.Tail`: 4 steps each in `partitions` ranges), interpreted as a B200's: the launch
    takes the tail, its partials an output, where an epilogue's side tiles kept its tiles whole (row 17896);
    its whole wave's tiles and a tail tile one program walks copy their side tiles under their products, a
    tail tile several programs walk is loaded by the program combining it, as a product's are
    (`mosaic_gpu._SideAwaits`): the update exact."""
    from kernel_outputs import launched_outputs

    from dew.nn.kernels.templates import tail

    rows, depth, width = 256, 256, 192
    rng = np.random.default_rng(17896)
    x = jnp.asarray(rng.integers(-2, 3, (rows, depth)), jnp.bfloat16)
    dy = jnp.asarray(rng.integers(-2, 3, (rows, width)), jnp.bfloat16)
    momentum = jnp.asarray(rng.integers(-8, 9, (depth, width)), jnp.float32)

    def gradient(x, dy, momentum):
        with generation.assumed("sm100"):
            return mosaic_tgmm.tgmm(x, dy, np.asarray([rows], np.int32), tiles=tiling.Tiles(
                128, 64, 64, 3, 1, family="tcgen05"), out_dtype=jnp.float32, multiprocessors=4, dense=True,
                interpret=grouped_launch.INTERPRETED, epilogue=lambda sums, momentum: momentum * 0.5 + sums,
                epilogue_operands=(momentum,), epilogue_axes=SIDE_TILES[:1],
                balanced=tail.Tail(waves=1, iterations=8, partitions=partitions, steps=4))

    ((_, (partials, got)),) = launched_outputs(gradient, x, dy, momentum)
    assert partials.dtype == np.float32 and partials.ndim == 5, partials.shape
    want = np.asarray(momentum) * 0.5 + np.asarray(x, np.float32).T @ np.asarray(dy, np.float32)
    np.testing.assert_array_equal(np.asarray(got).reshape(depth, width), want)


def _side_tiled_launch(kernel: str, block_n: int = 64, *, side_slots: int = 1, scaled: bool = False):
    """A B200's launch of four one-CTA tiles at one accumulator turn over two programs, each program's
    second tile's side tiles restaged after its first's: `gmm`'s dense product (256 rows of 64 by two
    `block_n`-column tiles at 128 x `block_n`; at 128 columns, two of tcgen05's 64-column read-outs a tile,
    their side tiles in `side_slots` stagings) through `_side_summed`, `scaled` by a row's value (a side
    along no column), or `tgmm`'s dense kernel gradient (64 rows into 512 x 128 at 128 x 128) through a
    momentum's update, a side tile of its gradient's shape; and its operands."""
    if kernel == "gmm":
        def launched(x, w, gate, up, *rows):
            with generation.assumed("sm100"):
                return mosaic_gpu.gmm(x, w, jnp.asarray([256], jnp.int32), tiles=tiling.Tiles(
                    128, block_n, 64, 2, 1, family="tcgen05", turns=1, side_slots=side_slots),
                    transpose_rhs=False, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16,) * 2,
                    multiprocessors=2, dense=True, balanced=False, epilogue=_side_summed,
                    epilogue_operands=(gate, up, *rows), epilogue_axes=SIDE_TILES + (("rows",),) * len(rows))

        return launched, (jnp.zeros((256, 64), jnp.bfloat16), jnp.zeros((1, 64, 2 * block_n), jnp.bfloat16),
                          *(jnp.zeros((256, 2 * block_n), jnp.bfloat16),) * 2,
                          *((jnp.zeros((256,), jnp.bfloat16),) if scaled else ()))

    def gradient(x, dy, momentum):
        with generation.assumed("sm100"):
            return mosaic_tgmm.tgmm(x, dy, np.asarray([64], np.int32), tiles=tiling.Tiles(
                128, 128, 64, 2, 1, family="tcgen05", turns=1), out_dtype=jnp.float32, multiprocessors=2,
                dense=True, balanced=False, epilogue=lambda sums, momentum: momentum * 0.5 + sums,
                epilogue_operands=(momentum,), epilogue_axes=SIDE_TILES[:1])

    return gradient, (jnp.zeros((64, 512), jnp.bfloat16), jnp.zeros((64, 128), jnp.bfloat16),
                      jnp.zeros((512, 128), jnp.float32))


def _launch_tables(function, operands: tuple) -> dict[int, np.ndarray]:
    """The integer operands of `function`'s first launch (its group tables), by place, as its program
    computes them from `operands` before the launch: what the protocol checker reads of its global memory
    (`ring_protocol.programs`' `known`)."""
    import ring_protocol
    from jax.extend import core as jcore

    from dew.nn.programs import called

    def launched(jaxpr: jcore.Jaxpr, consts, values: list) -> list:
        held = dict(zip((*jaxpr.constvars, *jaxpr.invars), (*consts, *values), strict=True))
        for equation in jaxpr.eqns:
            read = [atom.val if isinstance(atom, jcore.Literal) else held[atom] for atom in equation.invars]
            if equation.primitive.name == "mpmd_map":
                return read
            inner = called(equation)
            if inner is not None and next(ring_protocol._bodies(inner), None) is not None:
                return launched(inner, inner.consts, read)
            out = equation.primitive.bind(*read, **equation.params)
            held.update(zip(equation.outvars, out if equation.primitive.multiple_results else [out],
                            strict=True))
        raise ValueError("the program launches no kernel")

    closed = jax.make_jaxpr(function)(*operands)
    return {place: value for place, value in enumerate(map(np.asarray, launched(
        closed.jaxpr, closed.consts, list(operands)))) if value.dtype.kind in "iu"}


@pytest.mark.parametrize("kernel", ["gmm", "tgmm"])
def test_a_tcgen05_epilogue_copies_its_whole_side_tiles_before_it_awaits_the_products_in_every_interleaving(
        kernel):
    """tcgen05's epilogue issues each tile's whole side tiles' copies before it awaits the tile's products
    (`mosaic_gpu._SideAwaits`, `persistent.PersistentWalk.finishing`), a product's (`gmm`) and a kernel
    gradient's (`tgmm`) alike, as their programs' synchronization traces it (`ring_protocol.programs`):
    the epilogue's first copy before its first wait on any barrier but its copies', where the products'
    commit is; and every interleaving of its roles holds (`explore`): no copy refills a side tile's
    staging its last tile's finish still reads, none left unawaited (row 17645)."""
    from ring_protocol import explore

    epilogue, threads, arrivals = _epilogue_program(*_side_tiled_launch(kernel))
    loads = [at for at, event in enumerate(epilogue) if event.kind == "load"]
    copies = {epilogue[at].argument for at in loads}
    awaited = [at for at, event in enumerate(epilogue) if event.kind == "wait" and event.at not in copies]
    assert loads and awaited and loads[0] < awaited[0], [(event.kind, event.at) for event in epilogue[:12]]
    assert explore(threads, arrivals) > 0


def _epilogue_program(launched, operands: tuple) -> tuple:
    """`launched`'s first launch's synchronization on two programs (`ring_protocol.programs`, its group
    tables read as its program computes them, `_launch_tables`): the epilogue's events (the warpgroup's that
    loads and stores), every warpgroup's, and their arrivals."""
    from generation_support import on_the_host
    from ring_protocol import programs

    with on_the_host():
        tables = _launch_tables(launched, operands)
        threads, arrivals = programs(launched, *operands, threads=2, known=lambda place, _: tables.get(place))
    (epilogue,) = [program for program in threads
                   if any(event.kind == "load" for event in program)
                   and any(event.kind == "store" for event in program)]
    return epilogue, threads, arrivals


def test_a_tcgen05_epilogue_staging_its_side_tiles_in_chunks_copies_each_next_chunk_as_it_reads_one():
    """tcgen05's epilogue reading each 128 x 128 tile of a product out 64 columns at a time (its read-out),
    its side tiles along its columns staged a chunk at a time in two slots (`Tiles.side_slots`) and a row's
    value once a tile (`allocations.side_plan`): its next chunk's copies issued before it awaits a chunk's
    (`mosaic_gpu._finished`), two chunks' copies of each side along its columns in flight as it awaits the
    first, beside the row's value's one, their latency under the last chunk's epilogue and stores, each
    staging refilled as often as the others, a tile at a time, as its program's synchronization traces it
    (`ring_protocol.programs`); and every interleaving of its roles holds (`explore`): no copy refills a
    slot a chunk still reads, none left unawaited. Each chunk's copied and awaited as it was read out, a
    B300's adapted shift's one-CTA tile ran at 0.60x XLA's (row 17914); its shares, a row's value each,
    were restaged in both slots, a chunk at a time (its review)."""
    from collections import Counter

    from ring_protocol import explore

    epilogue, threads, arrivals = _epilogue_program(*_side_tiled_launch("gmm", block_n=128, side_slots=2,
                                                                        scaled=True))
    loads = [at for at, event in enumerate(epilogue) if event.kind == "load"]
    copied = Counter(epilogue[at].argument for at in loads)
    first = next(at for at, event in enumerate(epilogue) if event.kind == "wait" and event.at in copied)
    in_flight = {epilogue[at].argument for at in loads if at < first}
    assert len(in_flight) == 2 * len(SIDE_TILES) + 1, [(event.kind, event.at) for event in epilogue[:16]]
    assert len(set(copied.values())) == 1, copied
    assert explore(threads, arrivals) > 0


def test_a_b300s_epilogue_copying_its_sides_as_it_finishes_prices_each_tiles_wait():
    """A B300 gated site's read (`_streams_read`: 32768 rows into four streams of 2048) at a pair 128 x 64
    tile of two programs, a one-program pair 128 x 128 and a one-CTA 128 x 64 tile pinned, each walking its
    tiles' accumulators in two turns: each walk prices every tile's wait on its side tiles' copies on its
    consumers' chain (`pricing.side_awaits`, `SplitWalk.awaited`), at least a copy's measured seconds, the
    one-program tile's quote, finishing-bound, more than without them; its finish behind the last tile's
    finds the products done, whether its copies were issued before them (the one-CTA tile's, staged whole:
    wave 26 measured it 327 us against 329 us copied as it finished) or after. At one turn, where its next
    products wait on its finish, the one-CTA tile's copies are issued before its products (`early`, which its
    own walk hides: `test_a_b200s_one_step_read_waits_on_its_early_copies_past_its_products`), but on a
    balanced tail's tiles several programs walk, as many as the busiest program's range reaches, each of
    which it may combine, arriving last (ranges [0, 2), [2, 5) and [5, 8) over two four-step tiles: the
    middle one both), in series at two programs a multiprocessor (row 17645)."""
    from dew.nn.kernels.templates import tail
    from dew.nn.kernels.templates.gemm import pricing

    step, shapes = _streams_read(rows=32768)
    with generation.assumed("sm103"), tuning.seen() as seen:
        target = generation.gpu_target()
        jax.eval_shape(step, *shapes)
        (op, ba), = [(each.op, each.arguments) for each in seen
                     if isinstance(each.op, grouped_matmul.MosaicGmm)
                     and each.arguments.arguments["hooks"].epilogue is not None]
        derived = op.derived(ba, target)
        pair, one = "tcgen05.pair", "tcgen05"
        one_cta = {"block_n": 64, "stages": 3, "cluster": 1, "family": one, "programs": 2, "turns": None}
        pins = {"pair 64": {**one_cta, "cluster": 2, "family": pair},
                "pair 128 one program": {**one_cta, "block_n": 128, "stages": 4, "cluster": 2, "family": pair,
                                         "programs": 1},
                "one-CTA 64": one_cta, "one-CTA 64 one turn": {**one_cta, "turns": 1}}
        read = {name: op._priced(ba, dataclasses.replace(derived, **tile), target)
                for name, tile in pins.items()}
        family = pricing.family_of(tiling.Tiles(128, 64, 64, 3, 1, family=one), jnp.bfloat16, target)
    fixed, _ = target.copy_latency
    for name in ("pair 64", "pair 128 one program", "one-CTA 64"):
        assert read[name].awaited * read[name].step_seconds >= fixed, (name, read[name])
    pinned = read["pair 128 one program"]
    assert pinned.seconds(1) > dataclasses.replace(pinned, awaited=0.0).seconds(1), pinned
    early = read["one-CTA 64 one turn"]
    assert early.awaited_early and early.awaited * early.step_seconds >= fixed, early

    sides = (("rows", "columns"), jnp.bfloat16), (("rows", "columns"), jnp.bfloat16)
    with generation.assumed("sm103"):
        waits = {partitions: pricing.side_awaits(family, (128, 64), 64, sides, target, turns=1,
                                                 tail=tail.Tail(waves=1, iterations=8, partitions=partitions,
                                                                steps=4))
                 for partitions in (2, 3)}
    assert waits[2][1] == 0 and waits[3][1] == 2 and waits[3][0] >= fixed, waits
    # The middle range's combiner loads both tiles in series, though its multiprocessor holds two programs.
    walk = read["one-CTA 64 one turn"]
    shared = dataclasses.replace(walk, awaited=waits[3].seconds / walk.step_seconds,
                                 awaited_tiles=waits[3].tiles, awaited_early=waits[3].early)
    unshared = dataclasses.replace(shared, awaited=0.0)
    assert round((shared.finished() - unshared.finished()) / shared.awaited) == 2, (shared, unshared)


def test_a_b200s_one_step_read_waits_on_its_early_copies_past_its_products():
    """A B200 gated site's read at a one-CTA 128 x 64 tile of two programs at one turn, its side tiles copied
    before its products (`pricing.Awaits.early`): of a rank of 64, one 64-deep step a tile, its own step
    hides little of a copy's wait (the other program's step runs while it waits), the rest priced past its
    products in its finish (row 17895: it was priced none, then hidden by both programs' steps);
    of a rank of 2048, 32 steps a tile, its walk outlasts the copies, none priced past them. Its 37888 rows
    fill whole waves of its tiles (296 row tiles by 128 column tiles over 296 programs): no balanced tail."""
    finished = {}
    for rank in (64, 2048):
        step, shapes = _streams_read(rows=37888, rank=rank)
        with generation.assumed("sm100"), tuning.seen() as seen:
            target = generation.gpu_target()
            jax.eval_shape(step, *shapes)
            (op, ba), = [(each.op, each.arguments) for each in seen
                         if isinstance(each.op, grouped_matmul.MosaicGmm)
                         and each.arguments.arguments["hooks"].epilogue is not None]
            tile = dataclasses.replace(op.derived(ba, target), block_n=64, stages=3, cluster=1,
                                       family="tcgen05", programs=2, turns=1, side_slots=1)
            assert op._admits(ba, tile, target) and op.legal(ba, tile, target), tile
            walk = op._priced(ba, tile, target)
        assert walk.awaited > 0 and walk.awaited_early, walk
        finished[rank] = walk.finished(), dataclasses.replace(walk, awaited=0.0).finished()
    assert finished[64][0] > finished[64][1], finished
    assert finished[2048][0] == finished[2048][1], finished


def test_a_b300s_ragged_tile_prices_the_side_columns_its_last_piece_copies():
    """A B300 tcgen05 tile 160 columns wide, read out 64 at a time, its epilogue's side of a tile's rows by
    its columns staged a read-out chunk at a time beside a row's value staged once (`allocations.side_plan`):
    the bytes its finish's copies move are its own columns', 64, 64 and its ragged last piece's 32
    (`SidePlan.spans`, as its launch copies them), its first piece's the row's and its first chunk's, where
    three whole 64-column pieces were priced, a fifth more; and its finish waits on each piece's copy at
    its own bytes (row 18002)."""
    from dew.nn.kernels.templates.gemm import pricing

    tile = tiling.Tiles(128, 160, 64, 3, 1, family="tcgen05", side_slots=2)
    bf16, f32 = jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)
    with generation.assumed("sm103"):
        target = generation.gpu_target()
        family = pricing.family_of(tile, bf16, target)
        awaits = pricing.side_awaits(family, (128, 160), 64, ((("rows", "columns"), bf16), (("rows",), f32)),
                                     target, turns=2, slots=2)
    assert awaits.pieces == ((128 * 64 * 2 + 128 * 4, 64, 1), (128 * 64 * 2, 64, 1),
                             (128 * 32 * 2, 32, 1)), awaits
    assert awaits.moved == 128 * 160 * 2 + 128 * 4, awaits
    # Its finish's quote (`SplitWalk.finished`, a byte a step): each next piece's copy waits at its own bytes
    # past the epilogue of the 64-column piece before it, which hides the short last copy wholly and a full
    # one's in part, where each piece's epilogue was priced a third of the tile's.
    chunk = 128 * 48 * 2
    walk = pricing.SplitWalk(1, 1, 1, 1, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, finishing=chunk * 160 / 64,
                             awaited_pieces=awaits.pieces, awaited_bytes=awaits.moved, stores=1)
    first, full, _ = awaits.pieces
    assert walk.finished() == chunk * 160 / 64 + first.moved + full.moved - chunk, walk


def test_a_b300s_gated_read_holds_two_side_stagings_wherever_its_plan_holds_them():
    """A B300 gated site's read (`_streams_read`: 32768 rows into four streams of 2048), its streams' tiles
    staged a read-out chunk at a time at a pair's 128 x 64 tile of one, two and three programs a
    multiprocessor at one accumulator turn: two stagings of each (`Tiles.side_slots`), each next chunk's
    copied into one as the last one's is read out of the other, taken wherever the call holds them at its
    ring and programs (`legal`: the planner holding the second staging's shared memory), at several
    programs too, and priced under one staging's (row 17914's review: a second staging at three programs
    held no third program's shared memory, which its plan refuses, not its count of programs)."""
    step, shapes = _streams_read(rows=32768)
    with generation.assumed("sm103"), tuning.seen() as seen:
        target = generation.gpu_target()
        jax.eval_shape(step, *shapes)
        (op, ba), = [(each.op, each.arguments) for each in seen
                     if isinstance(each.op, grouped_matmul.MosaicGmm)
                     and each.arguments.arguments["hooks"].epilogue is not None]
        derived = op.derived(ba, target)
        held = {}
        for programs in (1, 2, 3):
            tile = dataclasses.replace(derived, block_n=64, cluster=2, family="tcgen05.pair",
                                       programs=programs, turns=1, side_slots=1)
            slotted = dataclasses.replace(tile, side_slots=2)
            if op.legal(ba, tile, target) and op.legal(ba, slotted, target):
                held[programs] = op._walk_seconds(ba, slotted, target), op._walk_seconds(ba, tile, target)
    assert any(programs > 1 for programs in held), held
    assert all(two < one for two, one in held.values()), held


def test_an_underfilled_waves_side_copies_share_the_memory_among_the_tiles_it_holds():
    """A B300 gated site's read of 512 rows (`_streams_read`), fewer one-CTA 128 x 64 tiles than its
    multiprocessors, its sides copied as each tile finishes (its accumulators in two turns): its finish's
    wait on them the same at one program a multiprocessor as at two (`pricing.SplitWalk.finished`: its
    copies at once its tiles' consumers', whatever its configured residency), where its configured programs'
    copies on every multiprocessor charged the second program's tile twice each byte's seconds (row 17914's
    review)."""
    step, shapes = _streams_read(rows=512, width=256)
    with generation.assumed("sm103"), tuning.seen() as seen:
        target = generation.gpu_target()
        jax.eval_shape(step, *shapes)
        (op, ba), = [(each.op, each.arguments) for each in seen
                     if isinstance(each.op, grouped_matmul.MosaicGmm)
                     and each.arguments.arguments["hooks"].epilogue is not None]
        one_cta = dataclasses.replace(op.derived(ba, target), block_n=64, stages=3, cluster=1,
                                      family="tcgen05", turns=None, side_slots=1)
        walks = {programs: op._priced(ba, dataclasses.replace(one_cta, programs=programs), target)
                 for programs in (1, 2)}
    assert all(walk.stores < walk.multiprocessors and walk.awaited_bytes > 0
               for walk in walks.values()), walks
    assert walks[1].finished() == walks[2].finished(), walks


def test_a_b300s_one_turn_tile_of_two_programs_prices_each_ones_finish_beside_the_others_products():
    """A B300 gated site's read (`_streams_read`: 32768 rows into four streams of 2048) at a one-CTA 128 x 64
    tile, two programs a multiprocessor at one accumulator turn each: one program's finish runs beside the
    other's products, as a tile's at two turns does beside its next tile's (`SplitWalk.seconds`), so its
    price is within a tenth of the two-turn tile's and under one program's at one turn, as wave 28 measured
    them (343.8, 332 and 558.9 us), where its one turn priced 600 us, past the one program's (row 17868)."""
    step, shapes = _streams_read(rows=32768)
    with generation.assumed("sm103"), tuning.seen() as seen:
        target = generation.gpu_target()
        jax.eval_shape(step, *shapes)
        (op, ba), = [(each.op, each.arguments) for each in seen
                     if isinstance(each.op, grouped_matmul.MosaicGmm)
                     and each.arguments.arguments["hooks"].epilogue is not None]
        one_cta = dataclasses.replace(op.derived(ba, target), block_n=64, stages=3, cluster=1,
                                      family="tcgen05", programs=2, side_slots=1)
        # Each arm's turns stated: its family's two (a tile states only fewer), or one.
        tiles = {name: dataclasses.replace(one_cta, **fields)
                 for name, fields in (("two turns", {"turns": None}), ("one turn", {"turns": 1}),
                                      ("one program one turn", {"turns": 1, "programs": 1}))}
        assert all(op._admits(ba, tile, target) and op.legal(ba, tile, target)
                   for tile in tiles.values()), tiles
        walks = {name: op._priced(ba, tile, target) for name, tile in tiles.items()}
    assert [walk.turns for walk in walks.values()] == [2, 1, 1], walks
    seconds = {name: walk.seconds(1) for name, walk in walks.items()}
    assert seconds["one turn"] <= 1.1 * seconds["two turns"], seconds
    assert seconds["one turn"] < seconds["one program one turn"], seconds


def test_a_b300s_kernel_gradient_prices_its_side_reads_whether_or_not_their_wait_hides():
    """A B300's kernel gradient over 1024 tokens of 2048 into 8192 storing a momentum's update
    (`test_gemm_template._momentum`: its fp32 tile, two column vectors and a row vector beside each tile) at
    its derived tile at one accumulator turn, where its side tiles' copies are issued before its products
    (`pricing.Awaits.early`), whose walk over its 1024 tokens hides their wait, none priced past them (row
    17895): its quote still more than the bare gradient's at that tile, the sides' bytes read whatever
    hides their latency (`MosaicTgmm._priced`'s `stored`; row 17645), and its update's own work priced as
    its consumers issue it (`pricing.finishing_seconds`, a product's statement, row 17890: none was)."""
    from test_gemm_template import _momentum

    from dew.nn.kernels.templates.gemm import hooks

    tokens, depth, width = 1024, 2048, 8192
    f32, bf16 = jnp.float32, jnp.bfloat16

    def gradient(x, dy, *sides):
        epilogue = None if not sides else Hook(hooks.ColumnLocal(_momentum), tuple(
            Side(side, side_axes) for side, side_axes in zip(sides, (
                ("groups", "rows", "columns"), ("columns",), ("columns",), ("rows",)), strict=True)))
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm_t(x, dy, None, out_dtype=f32, epilogue=epilogue)

    operands = (jax.ShapeDtypeStruct((tokens, depth), bf16), jax.ShapeDtypeStruct((tokens, width), bf16))
    sides = (jax.ShapeDtypeStruct((1, depth, width), f32), *(jax.ShapeDtypeStruct((width,), f32),) * 2,
             jax.ShapeDtypeStruct((depth,), f32))
    with generation.assumed("sm103"):
        target = generation.gpu_target()
        walks = []
        for each in (sides, ()):
            with tuning.seen() as seen:
                jax.eval_shape(gradient, *operands, *each)
            (op, ba), = [(call.op, call.arguments) for call in seen
                         if isinstance(call.op, grouped_matmul.MosaicTgmm)]
            tile = walks[0][1] if walks else dataclasses.replace(op.derived(ba, target), turns=1)
            walks.append((op._priced(ba, tile, target), tile))
    (updated, _), (bare, _) = walks
    assert updated.awaited_early and updated.awaited > 0, updated
    assert updated.finished() == dataclasses.replace(updated, awaited=0.0).finished(), updated
    assert updated.finishing > 0 and updated.finished() > 0, updated
    assert updated.seconds(1) > bare.seconds(1), (updated, bare)


def test_a_b300s_read_out_prices_each_outputs_commits_independently():
    from dew.nn.kernels.templates.gemm.hooks import Hooks

    with generation.assumed("sm103"):
        target = generation.gpu_target()
        # Keep total output bytes and loads fixed. Two distinct bf16 stores issue two
        # fences where a single fp32 output of the same width issues one.
        tile = dataclasses.replace(TILE, staging=(32, 2))
        launch = grouped_matmul.MosaicGmm()
        x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
        w = jax.ShapeDtypeStruct((1, 256, 128), jnp.bfloat16)

        def wait(hooks):
            args = launch.bind(x, w, np.asarray([256], np.int32), hooks=hooks, dense=True,
                               trans_rhs=False, interpret=False, out_dtype="float32")
            walk = launch._priced(args, tile, target)
            return walk.loaded * walk.step_seconds

        both = Hooks(epilogue=ColumnLocal(lambda a: (a, -a)), out_dtypes=("bfloat16",) * 2)
        assert target.fence_latency is not None
        fixed, _ = target.fence_latency
        assert round((wait(both) - wait(Hooks())) / fixed) == 4


@COMPILES_ON_CPU
def test_two_resident_programs_store_the_gate_and_its_logits_without_spilling():
    """Replaying a gated read stores both arrays for the reverse pass. A
    two-CTA pair must stage them at a width that leaves both programs resident."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import assembled

    def gate(acc):
        logits = acc.astype(jnp.bfloat16)
        return logits, (1 / (1 + jnp.exp(-logits.astype(jnp.float32)))).astype(logits.dtype)

    def product(x, w):
        return gemm.gemm(x, w, out_dtype=x.dtype, out_dtypes=(x.dtype, x.dtype),
                         epilogue=Hook(ColumnLocal(gate)))

    args = tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in ((8192, 256), (256, 8192)))
    tile = dataclasses.replace(PAIRED, block_n=64, stages=2, grid_block_n=16, programs=2)
    with (generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}),
          jax.default_matmul_precision("tensorfloat32")):
        binary, = assembled.binaries(lowered_for(product, args, "sm103").compile(), spills=True)
    assert not binary.frame and not binary.spills


def test_a_b300s_kernel_gradient_charges_its_side_reads_once():
    """A B300's kernel gradient through a column-local momentum update at 37 x 4 tiles, one wave
    (`_column_local_gradient`, row 17765), its accumulators in two turns, its whole side tiles copied as each
    tile finishes (`pricing.Awaits.moved`): its quote past the bare gradient's at its tile by its side tiles'
    bytes at the memory's rate once, at most a third more for each tile's copy latency, where its stored
    stream and its finish's copies charged them both (row 17914's review)."""
    from dew._rime import facts as cost

    gradient, shapes = _column_local_gradient(depth=37 * 128, width=4 * 128)
    with generation.assumed("sm103"):
        target = generation.gpu_target()
        walks = []
        for each in (shapes, shapes[:2]):
            bare = len(each) == 2

            def called(*operands, bare=bare):
                if not bare:
                    return gradient(*operands)
                with generation.chosen(grouped_matmul="mosaic"):
                    return gemm.gemm_t(*operands, None, out_dtype=jnp.float32,
                                       precision=jax.lax.Precision.DEFAULT)

            with tuning.seen() as seen:
                jax.eval_shape(called, *each)
            [(op, ba, config)] = [(call.op, call.arguments, call.config) for call in seen
                                  if isinstance(call.op, grouped_matmul.MosaicTgmm)]
            # Each at the update's pinned tile (`_column_local_gradient`'s, its family's two turns).
            tile = walks[0][1] if walks else config
            walks.append((op._priced(ba, tile, target), tile))
    (updated, _), (plain, _) = walks
    sides = cost.stored(*shapes[2:]) / target.memory_rate
    assert updated.awaited > 0 and not updated.awaited_early, updated
    # Isolate the copy cost from the arithmetic and the two additional store fences
    # incurred by reading 32 columns where the bare tile reads 64.
    matched = dataclasses.replace(plain, loaded=updated.loaded, finishing=updated.finishing)
    assert sides <= updated.seconds(1) - matched.seconds(1) <= 4 / 3 * sides, (updated, plain, sides)
    assert updated.seconds(1) > matched.seconds(1) > plain.seconds(1)
    # Split products write bare fp32 partials before the update consumes the combined sum.
    # Their read-out overhead grows with the number of waves, independently of the hook.
    def overhead(walk, splits):
        return walk.seconds(splits) - dataclasses.replace(walk, partial_load=0).seconds(splits)

    assert overhead(updated, 4) > overhead(updated, 2) > 0
    assert updated.partial_load == plain.partial_load and updated.partial_load > 0
    assert updated.seconds(4) == dataclasses.replace(updated, loaded=0).seconds(4)


def _adapted_shift(sources: int, *, named: bool = True):
    """An adapted anchored read's shift (row 17674) at a looped decoder's shapes: two batch rows of 4096
    tokens of 2048, the adapters' three rows of rank 32 (`[8192, 96] @ [96, 2048]`, grouped by batch row),
    its epilogue reading the state, `sources` sources, each one's share and batch row's `c_s`, its starts
    the site's own (`kernels.adapted_read.shifted`), the template `named` or chosen by default: six a looped
    read's sources, seventeen a long loop's."""
    from dew.nn.kernels import adapted_read

    tokens, width, depth, groups = 8192, 2048, 96, 2

    def shifted(low, matrix, state, shares, betas, *values):
        with generation.chosen(grouped_matmul="mosaic") if named else contextlib.nullcontext():
            return adapted_read.shifted(values, shares, low, matrix, starts=(1.0,) * sources, betas=betas,
                                        state=state)

    bf16, f32 = (functools.partial(jax.ShapeDtypeStruct, dtype=dtype)
                 for dtype in (jnp.bfloat16, jnp.float32))
    return shifted, (bf16((tokens, depth)), bf16((depth, width)), bf16((tokens, width)),
                     f32((tokens, sources)), f32((groups, sources, width)),
                     *(bf16((tokens, width)),) * sources)


def _packed_shift(sources: int, knots: int = 3):
    """An adapted anchored read's shift at `_adapted_shift`'s shapes, its bias term each row's interpolation
    of its knots' packed tables (`[knots * sources, width]` fp32 on `('whole', 'columns')`, its knot weights
    and its sources' shares `[knots, tokens]` and `[sources, tokens]` on `('whole', 'rows')`, each held whole
    beside its tile, `axes.WHOLE_AXIS`) computed in fp32 in the epilogue of the low-rank product the tensor
    cores sum (row 17943), its `sources` sources and its state read beside it."""
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    tokens, width, depth = 8192, 2048, 96
    bf16, f32 = (functools.partial(jax.ShapeDtypeStruct, dtype=dtype)
                 for dtype in (jnp.bfloat16, jnp.float32))

    def mixed(acc, state, tables, weights, shares, *values):
        out = state.astype(jnp.float32) + acc
        for source, value in enumerate(values):
            bias = sum(weight[:, None] * tables[knot * sources + source][None, :]
                       for knot, weight in enumerate(weights))
            out = out + shares[source][:, None] * (1.0 + bias) * value.astype(jnp.float32)
        return out.astype(jnp.bfloat16)

    def shifted(low, matrix, state, tables, weights, shares, *values):
        hook = Hook(ColumnLocal(mixed, rows_local=True), (
            Side(state, ("rows", "columns")), Side(tables, ("whole", "columns")),
            Side(weights, ("whole", "rows")), Side(shares, ("whole", "rows")),
            *(Side(value, ("rows", "columns")) for value in values)))
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm(low, matrix, None, epilogue=hook, out_dtype=jnp.bfloat16)

    return shifted, (bf16((tokens, depth)), bf16((depth, width)), bf16((tokens, width)),
                     f32((knots * sources, width)), f32((knots, tokens)), f32((sources, tokens)),
                     *(bf16((tokens, width)),) * sources)


def _combined_pulled(tokens=4096, experts=32, *, train_matrix=True):
    """A mixture's down projection of a SwiGLU its prologue (`activations.gated_hook`, the up its side) at a
    B300 step's shapes (4096 tokens of 8 routes over 32 experts, 512 to 2048), its rows weighed and summed
    into their tokens (`combined.Combined`), differentiated: its input gradient's epilogue pulls each slot's
    row back through its weight and the SwiGLU and sums the weights' partials (`gemm_route.combined_pulled`,
    `hooks.PulledCombined`)."""
    from dew.nn.activations import gated_hook
    from dew.nn.kernels.combined import Combined

    top_k, hidden, width = 8, 512, 2048

    def loss(gate, up, down, weights, order, table, sizes, cotangent):
        scales = jax.lax.stop_gradient(weights.ravel()[order])
        prologue = Hook(gated_hook("swiglu"), (Side(up, ("rows", "depth")),))
        out = gemm.gemm(gate, down, sizes, prologue=prologue, out_dtype=jnp.bfloat16,
                        scatter=Combined(order, table, weights, scales))
        return jnp.sum(out.astype(jnp.float32) * cotangent)

    slots = jax.ShapeDtypeStruct((tokens * top_k, hidden), jnp.bfloat16)
    return jax.grad(loss, argnums=(0, 1, 2, 3) if train_matrix else (0, 1, 3)), (
        slots, slots, jax.ShapeDtypeStruct((experts, hidden, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((tokens, top_k), jnp.float32),
        jax.ShapeDtypeStruct((tokens * top_k,), jnp.int32),
        jax.ShapeDtypeStruct((tokens, top_k), jnp.int32), jax.ShapeDtypeStruct((experts,), jnp.int32),
        jax.ShapeDtypeStruct((tokens, width), jnp.float32))


@COMPILES_ON_CPU
def test_a_b300s_adapted_shift_takes_the_template_by_default():
    """A B300's adapted anchored read's shift of six sources (`_adapted_shift`, row 17674), its launch chosen
    by default: one tcgen05 launch of its second product through its epilogue (`COMPILED`'s case compiles
    it spill-free; seventeen sources' arithmetic the residual reads' parity flow's)."""
    shifted, shapes = _adapted_shift(6, named=False)
    with generation.assumed("sm103"), tuning.seen() as launches:
        jax.eval_shape(shifted, *shapes)
    [config] = [each.config for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm)
                and each.arguments.arguments["hooks"].epilogue is not None]
    assert isinstance(config, tiling.Tiles) and config.family.startswith("tcgen05"), config


def test_a_b300s_adapted_shift_copies_each_side_tile_once_at_its_multiprocessors_share_of_the_memory():
    """A B300's adapted shift of six sources (`_adapted_shift`) at its derived tile over whole waves, every
    multiprocessor copying its tiles' sides at once: each tile's finish copies each side's tile once, its
    state's, sources' and their `c_s` columns' a chunk at a time, its sources' shares, a row's value each,
    whole (`allocations.side_plan`), its wait past them at least the busiest multiprocessor's copies at its
    share of the memory's rate (`pricing.SplitWalk.finished`). Priced at a copy's own rate alone (251 GB/s,
    nearly five times that share), its one-CTA 128 x 256 tile, its sides copied 32 columns a chunk, quoted
    under its memory's floor and ran at 0.60x XLA's (row 17914); its shares were copied a chunk at a time
    (its review)."""
    from dew.nn.kernels.templates.gemm import pricing

    shifted, shapes = _adapted_shift(6)
    with generation.assumed("sm103"), tuning.seen() as launches:
        target = generation.gpu_target()
        jax.eval_shape(shifted, *shapes)
        [(op, ba, tile)] = [(each.op, each.arguments, each.config) for each in launches
                            if isinstance(each.op, grouped_matmul.MosaicGmm)
                            and each.arguments.arguments["hooks"].epilogue is not None]
        assert isinstance(tile, tiling.Tiles), tile
        walk = op._priced(ba, tile, target)
        columns = pricing.tile_columns(tile, op.launch_family(ba, tile, target))
    # A consumer's share of the state's and sources' tiles (bf16), the six `c_s` columns' and shares (fp32).
    rows, f32, bf16 = tile.share, jnp.dtype(jnp.float32).itemsize, jnp.dtype(jnp.bfloat16).itemsize
    assert walk.awaited_bytes == 7 * rows * columns * bf16 + 6 * (columns + rows) * f32, (tile, walk)
    bare = dataclasses.replace(walk, awaited_pieces=())
    # The busiest multiprocessor's tiles' every consumer's side bytes, at its share of the memory's rate.
    copied = walk.stores // walk.multiprocessors * walk.consumers * walk.awaited_bytes
    assert walk.output >= walk.wave, walk
    assert ((bare.finished() - dataclasses.replace(bare, awaited_bytes=0.0).finished()) * walk.step_seconds
            >= copied * walk.multiprocessors / target.memory_rate), (tile, walk)


@COMPILES_ON_CPU
def test_a_b300s_combined_input_gradient_runs_its_pullback_on_its_plain_launchs_tcgen05_pair(monkeypatch):
    """A B300's combined mixture's input gradient (`_combined_pulled`) takes its pullback's epilogue on the
    launch its plain product takes (`gemm_route._keeps_tile`): the pair's tcgen05 family, the SwiGLU's
    pullback read out of tensor memory as narrow as its traced live set asks (`grouped_mosaic._read_out`:
    at 64 columns every tile spilled), its weights' sums over blocks its tile's chunks hold whole
    (`pricing.summed_block`), its tile's ptxas registers spill-free (`COMPILED`'s case)."""
    from dew.nn.kernels import fused_gemm
    from dew.nn.kernels.templates.gemm import quantized

    priced = fused_gemm.priced

    def separate_better(region, target):
        # Replay the decision with a losing fused arm. The pullback must still
        # honor the region price when both products fit.
        fused, apart, _ = priced(region, target)
        assert fused is not None and apart is not None and region.finish is not None
        # The first pass returns the activation cotangent and the slot sums.
        # A second pass differentiates the prologue. The matrix gradient reads
        # the weighted operand formed separately for this multi-tile width.
        shape = (region.rows, region.width)
        assert [v.aval.shape for v in region.separate.outvars] == [shape, (region.rows,)]
        [weigh] = region.following
        assert [v.aval.shape for v in region.native_rows.outvars] == [shape, shape]
        assert [v.aval.shape for v in weigh.outvars] == [shape]
        assert region.consumers.outvars[-1].aval.shape == region.finish.invars[0].aval.shape
        return priced(dataclasses.replace(region, launches=(fused + apart, region.launches[1])), target)

    for tokens, experts in ((4096, 32), (8192, 256)):
        gradient, shapes = _combined_pulled(tokens, experts)
        with generation.assumed("sm103"), tuning.seen() as launches:
            jax.eval_shape(gradient, *shapes)
        summed = [each.config for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm) and any(
            isinstance(form, quantized.Form) and form.summed
            for form in each.arguments.arguments["hooks"].out_forms or ())]
        assert summed, launches
        if experts == 32:
            assert all(isinstance(config, tiling.Tiles) and config.family == "tcgen05.pair"
                       for config in summed), (summed, launches)
    with monkeypatch.context() as patch, generation.assumed("sm103"), tuning.seen() as separate:
        patch.setattr(fused_gemm, "priced", separate_better)
        # A fresh signature so the binder derives the deliberately costlier launch.
        gradient, shapes = _combined_pulled(2048, 256)
        jax.eval_shape(gradient, *shapes)
    assert any(isinstance(each.op, grouped_matmul.MosaicGmm)
               and each.arguments.arguments["out_dtype"] == "float32" for each in separate), separate
    # Freezing the matrix leaves no reader of the weighted activation.
    with generation.assumed("sm103"), tuning.seen() as frozen:
        gradient, shapes = _combined_pulled(8192, 256, train_matrix=False)
        jax.eval_shape(gradient, *shapes)
    [stored] = [forms for each in frozen if isinstance(each.op, grouped_matmul.MosaicGmm)
                if (forms := each.arguments.arguments["hooks"].out_forms) and forms[-1].summed]
    assert len(stored) == 3  # gate and up cotangents, plus the route-weight partials


def _streams_read(tile=None, *, rows: int = 4096, width: int = 2048, rank: int = 256, interpret: bool = False,
                  kernel: str = "mosaic", single: bool = True, saved: bool = False):
    """A four-stream hyper-connection's read (row 16710) as one product: `rows` of `rank` by its gates' wide
    matrix (four `[rank, width]` matrices interleaved, `wide.interleaved`), each output column the mean of
    the four streams (`[rows, 4, width]`, a `runs` side, read in its own layout) each gated by its product's
    sigmoid, bf16, narrowed to `width` (`wide.Narrowed`); pinned at `tile` where given, on `kernel`'s
    route; its one output asked for as one (`single`, its form the epilogue's) or as a tuple of one; `saved`,
    its product rounded to bf16 first and kept for its reverse (`Narrowed.saved`, a gated site's)."""
    from dew.nn.kernels.templates.gemm.wide import Narrowed
    from dew.nn.kernels.templates.hooks import Side

    bf16 = jnp.dtype(jnp.bfloat16)

    def product(x, wide, streams):
        pinned = {} if tile is None else {grouped_matmul.MosaicGmm: tile}
        hook = Hook(Narrowed(_streams_mean, 4, bf16, rounded=bf16 if saved else None, saved=saved),
                    (Side(streams, ('rows', 'runs', 'columns')),))
        with generation.chosen(grouped_matmul=kernel), tuning.pinned(pinned):
            if saved:
                return gemm.gemm(x, wide, None, epilogue=hook, out_dtype=bf16, out_dtypes=(bf16, bf16),
                                 interpret_on_cpu=interpret)[0]
            if single:
                return gemm.gemm(x, wide, None, epilogue=hook, out_dtype=jnp.bfloat16,
                                 interpret_on_cpu=interpret)
            return gemm.gemm(x, wide, None, epilogue=hook, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16,),
                             interpret_on_cpu=interpret)[0]

    shapes = (jax.ShapeDtypeStruct((rows, rank), jnp.bfloat16),
              jax.ShapeDtypeStruct((rank, 4 * width), jnp.bfloat16),
              jax.ShapeDtypeStruct((rows, 4, width), jnp.bfloat16))
    return product, shapes


def _row_partials(rows: int = 4096, depth: int = 2048, width: int = 4096):
    """A dense product beside its rows' partial sums of its SiLU, each 64-column block's (`ROW_SUMMED`,
    `quantized.Form.summed`), `[width // 64, rows]` fp32, at its derived tile."""
    def product(x, w):
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm(x, w, None, epilogue=Hook(ROW_SUMMED), out_dtype=jnp.bfloat16,
                             out_dtypes=(jnp.bfloat16, jnp.float32))

    return product, (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                     jax.ShapeDtypeStruct((depth, width), jnp.bfloat16))


def _blockwise_scaled(depth: int = 7168):
    """DeepSeek-V3's blockwise FP8 routed product (`gemm.blockwise_fp8_product`: fp32 scales of 1 x 128
    activation tiles and 128 x 128 weight blocks) of 8192 rows of `depth` into 2048 over eight experts."""
    rows, width, groups = 8192, 2048, 8

    def product(x, w, row_scales, column_scales):
        with generation.chosen(blockwise_fp8="mosaic"):
            sizes = jnp.full((groups,), rows // groups, jnp.int32)
            return gemm.blockwise_fp8_product(x, w, sizes, row_scales, column_scales, out_dtype=jnp.bfloat16)

    return product, (jax.ShapeDtypeStruct((rows, depth), jnp.float8_e4m3fn),
                     jax.ShapeDtypeStruct((groups, width, depth), jnp.float8_e4m3fn),
                     jax.ShapeDtypeStruct((depth // 128, rows), jnp.float32),
                     jax.ShapeDtypeStruct((groups, depth // 128, width // 128), jnp.float32))


def _ragged_gradient():
    """A dense kernel gradient (1024 rows of 256 into 320, a narrow projection's: five 64-column swizzle rows)
    at one CTA's 128 x 160 tile, its sums promoted a window at a time at the suite's highest precision
    (`Tcgen05Rings._promoted`) and read out 64, 64 and 32 columns at a time (`stores.column_spans`): a tile
    no whole number of read-out chunks wide (row 17930: every chunk read 64 columns, past its 160)."""
    tile = tiling.Tiles(128, 160, 64, 3, 4, family="tcgen05")

    def gradient(x, dy):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicTgmm: tile}):
            return gemm.gemm_t(x, dy, None, out_dtype=jnp.float32)

    return gradient, (jax.ShapeDtypeStruct((1024, 256), jnp.bfloat16),
                      jax.ShapeDtypeStruct((1024, 320), jnp.bfloat16))


def test_a_narrow_kernel_gradient_prices_the_half_swizzle_alongside_whole_swizzles():
    """At five swizzle rows the widest whole-swizzle divisor misses a cheaper legal half-swizzle tile."""
    def gradient(x, dy):
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm_t(x, dy, None, out_dtype=jnp.float32)

    shapes = tuple(jax.ShapeDtypeStruct((32768, width), jnp.bfloat16) for width in (8192, 320))
    with generation.assumed("sm103"), tuning.seen() as seen:
        target = generation.gpu_target()
        jax.eval_shape(gradient, *shapes)
        [(op, ba, tile)] = [(each.op, each.arguments, each.config) for each in seen
                            if isinstance(each.op, grouped_matmul.MosaicTgmm)]
        alternative = tiling.Tiles(128, 160, 64, 3, 1, family="tcgen05")
        assert op.takes(ba, alternative, target)
        assert op._walk_seconds(ba, tile, target) <= op._walk_seconds(ba, alternative, target)
        for operands in (shapes, shapes[::-1]):
            bound = op.bind(*operands, jax.ShapeDtypeStruct((1,), jnp.int32), out_dtype="float32",
                            dense=True, interpret=False)
            selected = op.derived(bound, target)
            walk = op._priced(bound, selected, target)
            assert walk.holds(selected.splits)
            slices = 1
            while walk.holds(slices) and slices <= walk.steps:
                assert walk.seconds(selected.splits) <= walk.seconds(slices)
                slices += 1


def _biased_gated(acc, bias, up):
    """A column-local epilogue of a column vector and a tile beside the product: biased, then gated."""
    return (acc + bias[None, :]) * up.astype(jnp.float32)


def _ragged_product():
    """A dense product (1024 rows of 256 into 320) at one CTA's 128 x 160 tile through a column-local
    epilogue of a column bias and a gate tile (`_biased_gated`), read out 64, 64 and 32 columns at a time,
    its side tiles staged a chunk at a time in two slots (`Tiles.side_slots`), each next chunk's copied as
    the last one's is read out, the last chunk's 32 columns of them into its 64-column staging
    (`mosaic_gpu._spanned`, row 17930's review: its last chunk's sides copied and handed 64 wide)."""
    tile = tiling.Tiles(128, 160, 64, 3, 4, family="tcgen05", side_slots=2)

    def product(x, w, bias, up):
        hook = Hook(ColumnLocal(_biased_gated), (Side(bias, ("columns",)), Side(up, ("rows", "columns"))))
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
            return gemm.gemm(x, w, None, epilogue=hook, out_dtype=jnp.float32)

    bf16, f32 = (functools.partial(jax.ShapeDtypeStruct, dtype=dtype)
                 for dtype in (jnp.bfloat16, jnp.float32))
    return product, (bf16((1024, 256)), bf16((256, 320)), f32((320,)), bf16((1024, 320)))


def _blockwise_gradient():
    """DeepSeek-V3's blockwise FP8 routed kernel gradient (`gemm.blockwise_fp8_kernel_gradient`: fp32 scales
    of 128-row steps of each operand's rows) of 8192 routed rows over eight experts of whole 128-row steps,
    7168 deep by 2048 wide."""
    rows, depth, width, groups = 8192, 7168, 2048, 8

    def gradient(x_t, dy_t, blocks, row_scales, column_scales):
        with generation.chosen(blockwise_fp8="mosaic"):
            return gemm.blockwise_fp8_kernel_gradient(x_t, dy_t, blocks, row_scales, column_scales,
                                                      out_dtype=jnp.float32)

    return gradient, (jax.ShapeDtypeStruct((depth, rows), jnp.float8_e4m3fn),
                      jax.ShapeDtypeStruct((width, rows), jnp.float8_e4m3fn),
                      jax.ShapeDtypeStruct((groups,), jnp.int32),
                      jax.ShapeDtypeStruct((rows // 128, depth), jnp.float32),
                      jax.ShapeDtypeStruct((rows // 128, width), jnp.float32))


def _exact_fp8(tile):
    """The 4B's up projection (12,288 rows of 2560 into 9216) of FP8 codes, its matrix K-major, summed exactly
    in fp32 a 128-deep window at a time (`product_modes.eight`), pinned at `tile` 128 deep."""
    def product(x, w):
        with tuning.pinned({grouped_matmul.MosaicGmm: dataclasses.replace(tile, block_k=128)}):
            return grouped_matmul.MosaicGmm()(x, w, jnp.full((1,), 12288, jnp.int32), out_dtype="float32",
                                              trans_rhs=True, exact_sums=True, interpret=False)

    return product, (jax.ShapeDtypeStruct((12288, 2560), jnp.float8_e4m3fn),
                     jax.ShapeDtypeStruct((1, 9216, 2560), jnp.float8_e4m3fn))



def _gathered_pair_gradients():
    """A B300 mixture's gate and up kernel gradients (`gemm_route.kernel_gradients_beside`: 32768 tokens of
    2048 routed to 262144 rows over 256 experts, each projection 512 wide) in one launch at the tile it
    derives, its cotangents side by side and its rows read at their table once for both (row 17768)."""
    def gradients(tokens, table, sizes, d_gate, d_up):
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm_route.kernel_gradients_beside(tokens, (d_gate, d_up), sizes, table,
                                                      out_dtype=jnp.bfloat16, precision=None,
                                                      interpret_on_cpu=False)

    bf16, i32 = (functools.partial(jax.ShapeDtypeStruct, dtype=dtype) for dtype in (jnp.bfloat16, jnp.int32))
    return gradients, (bf16((32768, 2048)), i32((262144,)), i32((256,)), bf16((262144, 512)),
                       bf16((262144, 512)))

COMPILED = {
    "gated mlp, one CTA": ("sm100", lambda: _gated_product(dataclasses.replace(TILE, block_n=64))),
    "gated mlp, pair": ("sm100", lambda: _gated_product(dataclasses.replace(PAIRED, block_n=64))),
    "rounded gated mlp, two chunks": ("sm100",
                                      lambda: _rounded_gated(dataclasses.replace(TILE, block_n=128))),
    "balanced tail, B200": ("sm100", lambda: _tail_product("sm100", 4096, 4096, 4096)),
    "balanced tail, B300": ("sm103", lambda: _tail_product("sm103", 4096, 4096, 4096)),
    "dense, claimed, B200": ("sm100", lambda: _claimed_product(4096, 4096, 4096)),
    "delayed nvfp4 up projection": ("sm100", lambda: _nvfp4_chain_up()),
    "delayed nvfp4 up projection, plain activation": ("sm100", lambda: _nvfp4_chain_up(declared=False)),
    "qkv side by side, pair": ("sm103", lambda: _side_by_side(PAIRED)),
    "mxfp8 grouped kernel gradient, B300": ("sm103", _mx_gradient),
    "column-local kernel gradient read out narrow, B300": ("sm103", _column_local_gradient),
    "gathered gate and up kernel gradients side by side, B300": ("sm103", _gathered_pair_gradients),
    "mxfp8 projection, pair": ("sm100", _mxfp8_pair),
    "exactly summed product at one turn, B200": ("sm100", _exactly_summed),
    "exactly summed product at one turn, B300": ("sm103", _exactly_summed),
    "four streams' read, B200": ("sm100", lambda: _streams_read()),
    "an epilogue's three chunks rolled, B200": ("sm100", lambda: _rolled_product(
        tiling.Tiles(128, 192, 64, 2, 1, family='tcgen05'), 192)),
    "an epilogue's three chunks rolled, B300": ("sm103", lambda: _rolled_product(
        tiling.Tiles(128, 192, 64, 2, 1, family='tcgen05'), 192)),
    "row partials summed, B200": ("sm100", _row_partials),
    "four streams' read, its rounded product saved, B200": ("sm100", lambda: _streams_read(saved=True)),
    "gated pullback's sides by chunks, B200": ("sm100", _pulled_sides),
    "gated pullback's sides by chunks, B300": ("sm103", _pulled_sides),
    "combined pullback's input gradient, B300": ("sm103", _combined_pulled),
    "blockwise fp8 scaled windows, B200": ("sm100", _blockwise_scaled),
    "blockwise fp8 scaled windows, B300": ("sm103", _blockwise_scaled),
    "blockwise fp8 scaled windows, a prime count, B300": ("sm103", lambda: _blockwise_scaled(17 * 128)),
    "blockwise fp8 kernel gradient windows, B200": ("sm100", _blockwise_gradient),
    "blockwise fp8 kernel gradient windows, B300": ("sm103", _blockwise_gradient),
    "exactly summed fp8 product, B300": ("sm103", lambda: _exact_fp8(TILE)),
    "a kernel gradient's ragged read-out, B300": ("sm103", _ragged_gradient),
    "a product's ragged read-out of its chunked sides, B300": ("sm103", _ragged_product),
    "adapted read's shift of six sources, B300": ("sm103", lambda: _adapted_shift(6)),
    "adapted read's shift of six sources, its knots' tables held whole, B300": ("sm103",
                                                                               lambda: _packed_shift(6)),
}
"""tcgen05 on compile-only Blackwell: the paired gated MLP (once falling to mma.sync at 128 x 64);
`pricing.hook_stagings` (64 columns spilled under JAX 0.12.1.post4); `pricing.dense_tail`; delayed NVFP4 up
projection: codes two a byte (row 12743), scales stored transposed (row 12721); the 9B attention's q, k and v
side by side on the pair, each step's block the column tile's own matrix's (`PairedRing.load` of a chosen
source; one CTA's 128 x 256 before, row 15424); a block-scaled kernel gradient's scale tiles streamed beside
its rings, a kernel gradient's column-local epilogue at its narrowed read-out (row 17765), a mixture's gate
and up kernel gradients side by side over its rows gathered once (row 17768); an MXFP8
projection at its derived tile, the pair's, its scales copied to both CTAs' tensor memory
by the leader (row 16506); a hyper-connection's four streams read by its gates' product's epilogue, each
stream a run of one side, at its derived tile (row 16710); a dense product's rows' partial sums stored a
block a row of a transposed buffer (`quantized.BlockRows`); a mixture's down projection's input gradient
through its gated pullback's two sides, staged a chunk at a time (row 16796); DeepSeek-V3's blockwise FP8
product, each window's partial scaled by its fp32 scales as its epilogue promotes it, which loads them itself
as its plan does (row 17541; at seventeen windows too, its last load the rest), and its kernel gradient's, a
window a group's step (row 17619), and an FP8 product summed exactly a window at a time on tcgen05's rings (a
pair's product sums none exactly, `mosaic_gpu.pair_refuses`); an adapted read's bias term from its knots'
packed tables held whole beside its tile (`axes.WHOLE_AXIS`, row 17943)."""


def test_a_b200s_gated_mlp_pullback_named_apart_interprets_as_its_products_do_on_a_cpu():
    """A small gated MLP under minimal remat (`gated_mlp.wide_products`, its products interpreted on a CPU,
    `interpret_on_cpu`) on an assumed B200 with its SwiGLU's pullback named its own launch
    (`prologue_pullback="pallas"`): that launch (`pulled.launched`) interprets where the call's products do
    (`xla_products.interpreted`), where it lowered for the assumed GPU on the CPU's program and refused
    there (row 17645's review); its value, gradients and forward-over-reverse hold check 1."""
    from test_gated_mlp import _held_to_check_1, _minimal_remat

    from dew.nn.gated_mlp import wide_products
    from dew.nn.residuals import recomputing

    _, recomputed, retained = _minimal_remat()

    def minimal_wide(r, g, u, d):
        with recomputing(recomputed, retained=retained):
            return wide_products(r, (g, u, d), "swiglu", interpret_on_cpu=True)

    with (generation.assumed("sm100"), generation.chosen(grouped_matmul="mosaic", prologue_pullback="pallas"),
          generation.routes() as routes):
        _held_to_check_1(minimal_wide, "a named pullback's launch beside an sm100's products")
    assert {route.kernel for route in routes if route.choice == "prologue_pullback"} == {"pallas"}, routes


def test_a_b300s_kernel_gradient_reads_tensor_memory_out_at_its_planned_read_out():
    """A B300's kernel gradient through a column-local update at a tile staged 32 columns wide
    (`_column_local_gradient`, row 17765), its 4736 by 512 gradient 148 tiles, one wave of the B300's
    multiprocessors and no balanced tail's partials moved: every tensor-memory load its native launch traces
    is a consumer's 128 rows by the 32 columns its read-out plans (`hooks.read_out`, which its pricing traces
    its hook at and its register model holds), never tcgen05's 64-column chunk an emitter of its own read."""
    from jax._src.pallas.mosaic_gpu import primitives as gpu_prims
    from jax.core import ShapedArray

    from dew.nn import programs

    gradient, shapes = _column_local_gradient(depth=37 * 128, width=4 * 128)
    with generation.assumed("sm103"):
        traced = jax.make_jaxpr(gradient)(*shapes)
    loads = set()
    for eqn in programs.equations(traced.jaxpr, distinct=True):
        aval = eqn.outvars[0].aval if eqn.outvars else None
        if eqn.primitive is gpu_prims.async_load_tmem_p and isinstance(aval, ShapedArray):
            loads.add(aval.shape)
    assert loads == {(128, 32)}, loads


@COMPILES_ON_CPU
@pytest.mark.parametrize("case", COMPILED)
def test_a_tcgen05_launch_compiles_within_its_resources(case):
    """A tcgen05 launch (`COMPILED`) compiled by Mosaic for a compile-only Blackwell through ptxas: it lowers,
    within its shared and tensor memory, no register spilled."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    generation_name, build = COMPILED[case]
    found = compile_mosaic_kernels([support.KernelCase(f"tcgen05 {case}", build)], generation_name)
    assert not (failed := mosaic_failures(found)), "\n".join(failed)
    assert found and all(record.get("kernels") for record in found), found


PULLBACK_TILES = (dataclasses.replace(PAIRED, stages=3), tiling.Tiles(128, 64, 64, 3, 4, family='tcgen05'),
                  tiling.Tiles(128, 128, 64, 3, 4, warpgroups=2, family='mma.sync.fed'))
"""The tiles a mixture's gated pullback launch is weighed at on a B300: the pair's and one CTA's tcgen05 tiles
the stated tiles' register model took, and mma.sync's two consumers its derivation took beside them."""


def test_a_b300s_plain_two_sided_epilogue_reads_its_tile_out_a_chunk_at_a_time():
    """A mixture's down projection's input gradient through a plain hook of two side tiles and two outputs
    (`_pulled_sides`: no `ColumnLocal` declared) on a B300: its launch binds the epilogue column-local, as its
    whole program's cell of a row and a column computes it (`locality.bound`), and derives a tile that reads
    its accumulator and each side's same columns out a chunk at a time, where its sides staged whole spilled
    a one-CTA 128 x 64 tile's registers and stepped the launch down to mma.sync (row 17762)."""
    from dew.nn.kernels.templates.gemm.hooks import column_local

    step, shapes = _pulled_sides()
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as seen:
        jax.eval_shape(step, *shapes)
    launches = [each for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)]
    hooks = [each.arguments.arguments["hooks"] for each in launches]
    assert launches and all(column_local(each.epilogue) for each in hooks), hooks
    tiles = {each.config for each in launches}
    assert all(isinstance(tile, tiling.Tiles) and tile.family.startswith("tcgen05") and tile.staging
               for tile in tiles), tiles


def test_a_b200s_nvfp4_up_projections_codec_reads_its_plain_activation_column_local_as_proven():
    """A gated MLP's NVFP4 up projection on a B200 (`_nvfp4_chain_up`: SwiGLU of its gate's rounded product
    then quantization, `quantized.QuantizedRows`) of a plain activation, its SwiGLU undeclared: its launch
    binds the codec column-local, its activation's whole program restricted to a cell of a row and a column
    (`locality.proven`), as the declared SwiGLU's is (row 17762's review; its compile spill-free beside the
    declared one's, `COMPILED`)."""
    from dew.nn.kernels.templates.gemm.hooks import column_local

    def hooked(*, declared: bool) -> list:
        product, shapes = _nvfp4_chain_up(declared=declared)
        with generation.assumed("sm100"), tuning.seen() as seen:
            jax.eval_shape(product, *shapes)
        return [each for each in seen if getattr(each.arguments.arguments.get("hooks"), "epilogue", None)]

    plain = hooked(declared=False)
    assert plain and all(column_local(each.arguments.arguments["hooks"].epilogue) for each in plain)


@COMPILES_ON_CPU
def test_a_gated_prologues_pullback_compiles_within_its_registers_at_every_tile_its_model_admits():
    """A mixture's down projection's input gradient through its SwiGLU prologue's pullback, bound as
    `gemm._prologue_pulled` binds it on a B300 (131072 routed rows over 256 experts of 512 to 2048: the gate's
    and up's cotangents from theirs, the routed rows' mask beside): each tile of `PULLBACK_TILES` its
    register model admits (`candidate`, `_holds`) compiles with no register spilled, and one does. The model
    of the tiles a hook states alone admitted tcgen05's at 208 registers, where ptxas held 255 and spilled 60
    to 268 bytes (a 40-layer step's launch stepping down, `pricing.TRACED_HELD`)."""
    from algebra_support import swiglu_pulled
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import assembled

    rows, depth, width, experts = 131072, 512, 2048, 256
    bf16 = jnp.dtype(jnp.bfloat16)
    pulled = swiglu_pulled(bf16)

    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=bf16)
    sides = (shaped((rows, depth)), shaped((rows, depth)), jax.ShapeDtypeStruct((rows,), jnp.int32))
    op = grouped_matmul.MosaicGmm()
    with generation.assumed("sm103"):
        sizes = jax.ShapeDtypeStruct((experts,), jnp.int32)
        (_, arguments, options), _ = gemm._gemm_call(
            shaped((rows, width)), shaped((experts, depth, width)), sizes,
            None, (), (), ColumnLocal(pulled, rows_local=True), sides,
            (("rows", "columns"), ("rows", "columns"), ("rows",)), (bf16, bf16), several=True,
            transpose_rhs=True, interpret=False, precision=None, dense=False, paired=None, first=None,
            gather=None, scatter=None, summed_as=(bf16,))
        bound = op.bind(*arguments, **options)
        target = generation.gpu_target()
        admitted = [tile for tile in PULLBACK_TILES if op.candidate(bound, tile, target)
                    and op._holds(bound, tile, op.registers(bound, tile), target)]
        spilled = {}
        for tile in admitted:
            launch, operands = op.lowering(bound, tile)
            executable = lowered_for(launch, operands, "sm103").compile()
            spilled[tile.family] = [binary.spills for binary, _ in
                                    assembled.carried_entries(assembled.executable_thunks(executable))]
        modelled = {tile.family: op.registers(bound, tile) for tile in PULLBACK_TILES}
    assert admitted, modelled
    assert all(not any(each) for each in spilled.values()), (spilled, modelled)


def the_shared_mainloop_runs_exactly_on_blackwell():
    """`_on_tcgen05` on a B200 or a B300 itself (tests/test_gpu_gemm.py's cell)."""
    _on_tcgen05(interpret=False)


EPILOGUES = {
    "plain": ((), None, (jnp.bfloat16,)),
    "transposed": ((), None, (jnp.bfloat16,)),
    "bias": ((("bias", ("columns",)),), biased, (jnp.bfloat16,)),
    "row scale": ((("scale", ("rows",)),), scaled_rows, (jnp.float32,)),
    "two outputs": ((), doubled, (jnp.bfloat16, jnp.float32)),
}
"""Each case's epilogue side operands (drawn by name, with their launch axes), epilogue and
output dtypes; the cases the fold's old Blackwell mainloop's tests held."""


SIZES = (0, 70, 1, 129, 100, 0)


ROWS, DEPTH, WIDTH = 307, 128, 512


DRAWN = ("x", "w", "bias", "scale")


SEEDS = 8
"""Each site's declared draws (`reference_error.seeds_for` of the plain program on them)."""


def _draw(seed):
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(len(SIZES), DEPTH, WIDTH)) / np.sqrt(DEPTH), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(WIDTH,)), jnp.float32),
            jnp.asarray(rng.uniform(0.5, 2.0, size=(ROWS,)), jnp.float32))


def _epilogued(case: str, tiles: tiling.Tiles, *, interpret: bool):
    """The shared mainloop at `tiles` running `case`'s epilogue (`EPILOGUES`), over every multiprocessor of
    the GPU (one, interpreted)."""
    sides, epilogue, dtypes = EPILOGUES[case]
    programs = tiles.cluster if interpret else generation.gpu_target().multiprocessors

    def run(*inputs):
        drawn = dict(zip(DRAWN, inputs, strict=True))
        w = jnp.swapaxes(drawn["w"], 1, 2) if case == "transposed" else drawn["w"]
        outs = mosaic_gpu.gmm(drawn["x"], w, jnp.asarray(SIZES, jnp.int32), tiles=tiles,
                              transpose_rhs=case == "transposed", out_dtype=dtypes[0],
                              multiprocessors=programs,
                              interpret=grouped_launch.INTERPRETED if interpret else False, epilogue=epilogue,
                              epilogue_operands=tuple(drawn[name] for name, _ in sides),
                              epilogue_axes=tuple(axes for _, axes in sides),
                              out_dtypes=dtypes if len(dtypes) > 1 else None)
        return outs if isinstance(outs, tuple) else (outs,)
    return run


def _plain(case: str, *, truth: bool = False):
    """The program the mainloop stands for: each group's rows times its matrix summed wide, the rows past the
    routed ones zero, the epilogue, each output rounded once (in float64 as truth)."""
    sides, epilogue, dtypes = EPILOGUES[case]

    def run(*inputs):
        drawn = dict(zip(DRAWN, inputs, strict=True))
        wide = jnp.promote_types(drawn["x"].dtype, jnp.float32)
        acc = jax.lax.ragged_dot(drawn["x"], drawn["w"].astype(drawn["x"].dtype), jnp.asarray(SIZES),
                                 preferred_element_type=wide)
        acc = jnp.where((jnp.arange(ROWS) < sum(SIZES))[:, None], acc, 0)
        if epilogue is not None:
            acc = epilogue(acc, *(drawn[name] for name, _ in sides))
        outs = acc if isinstance(acc, tuple) else (acc,)
        return tuple(out.astype(jnp.float64 if truth else dtype)
                     for out, dtype in zip(outs, dtypes, strict=True))
    return run


def tcgen05s_epilogues_hold_check_1_on_blackwell(case, tiles):
    """On a B200 or B300 over every multiprocessor, `tiles` a CTA's or a pair's (`PAIRED`), where the
    interpreter's synchronization is the hardware's (tests/test_gpu_gemm.py's cells)."""
    assert_as_exact(jax.jit(_epilogued(case, tiles, interpret=False)), jax.jit(_plain(case)), _draw,
                    f"{case} at {tiles} on Blackwell", seeds=SEEDS, truth_fn=_plain(case, truth=True))


def _pair_gradient(out_dtype, *, k_major: bool = False, rows: int = 4096, depth: int = 1024,
                   width: int = 1024):
    """`mosaic_tgmm.tgmm`'s dense x^T dy on `PAIRED`, as cuBLASLt runs a B200's (cta_group::2): each CTA
    128 of 256 depth rows, operands' blocks split via `rings.Paired`; `k_major`, as blockwise FP8's lie."""
    def product(lhs, rhs):
        return mosaic_tgmm.tgmm(lhs, rhs, jnp.asarray([rows], jnp.int32), tiles=PAIRED, out_dtype=out_dtype,
                               multiprocessors=generation.gpu_target("sm100").multiprocessors, dense=True,
                               k_major=k_major)[0]

    shapes = tuple(jax.ShapeDtypeStruct((extent, rows) if k_major else (rows, extent), jnp.bfloat16)
                   for extent in (depth, width))
    return product, shapes


def pairs_dense_kernel_gradient_holds_check_1_on_blackwell(out_dtype, k_major):
    """`_pair_gradient` over a 4096-row step against XLA's x^T dy (tests/test_gpu_gemm.py's cell)."""
    product, shapes = _pair_gradient(out_dtype, k_major=k_major)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return tuple(rng.normal(size=shape.shape).astype(shape.dtype) for shape in shapes)
    def plain(lhs, rhs, wide=jnp.float32):
        lhs, rhs = (lhs.T, rhs.T) if k_major else (lhs, rhs)
        return jnp.dot(lhs.T.astype(wide), rhs.astype(wide),
                       precision=jax.lax.Precision.HIGHEST).astype(wide if wide == jnp.float64 else out_dtype)

    assert_as_exact(jax.jit(product), jax.jit(plain), draw, f"a pair's dense kernel gradient into "
                    f"{jnp.dtype(out_dtype).name} on Blackwell", seeds=SEEDS,
                    truth_fn=functools.partial(plain, wide=jnp.float64))


MX_PAIRS = {"128 x 64, two turns": dataclasses.replace(PAIRED, block_n=64, block_k=128),
            "128 x 128, one turn": dataclasses.replace(PAIRED, block_n=128, block_k=128, turns=1)}
"""The pair's block-scaled tiles: each CTA 64 of a 128-column product at the family's two accumulator turns,
or 128 of a 256-column product at one, its matrix's scales a slot of two tiles of rows (`ScaleRing`)."""


def _paired_block_gradient(recipe: str):
    """A paired gradient with unequal groups and an empty group between them."""
    from dew.nn.kernels import formats, grouped_quantized

    fmt, op = ((formats.MxFp8, gemm.MXFP8) if recipe == "mxfp8"
               else (formats.NvFp4Block, gemm.NVFP4_BLOCK_OP))
    tile = MX_PAIRS["128 x 128, one turn"]
    blocks = np.asarray([1, 0, 3], np.int32)
    orders = ((0, 0, 1), (0, 1, 0)) if recipe == "nvfp4_sliced" else ((), ())
    counts = blocks * (len(orders[0]) or 1)

    def operands(x, dy, *, tiled):
        for value, order in zip((x, dy), orders, strict=True):
            options = {"slices": order} if order else {}
            yield fmt.quantized(value, transpose=True, tiled=tiled, **options)

    def product(x, dy):
        pin = {grouped_quantized.MosaicMxTgmm: tile}
        with generation.chosen(**{op.choice: "mosaic"}), tuning.pinned(pin):
            return gemm.block_scaled_gradient(*operands(x, dy, tiled=True), counts, op)

    def reference(x, dy, wide=jnp.float32):
        with generation.chosen(mx_quantize="xla", nvfp4_quantize="xla"):
            left, right = (v.decoded(wide) for v in operands(x, dy, tiled=False))
        edges = np.cumsum(counts) * 128
        return jnp.stack([jnp.dot(left[:, start:end], right[:, start:end].T, precision="highest")
                          for start, end in zip((0, *edges[:-1]), edges, strict=True)])

    return product, reference


@COMPILES_ON_CPU
@pytest.mark.parametrize("recipe", ["mxfp8", "nvfp4", "nvfp4_sliced"])
def test_a_paired_gradient_reads_both_column_scale_tiles_without_spilling(recipe):
    from kernel_compile import lowered_for

    from dew.nn.kernels.templates import assembled

    product, _ = _paired_block_gradient(recipe)
    operands = (jax.ShapeDtypeStruct((512, 512), jnp.bfloat16),) * 2
    binaries = assembled.binaries(lowered_for(product, operands, "sm103").compile())
    assert binaries and all(not b.frame and not b.spills for b in binaries), binaries


def paired_block_gradient_holds_check_1(recipe: str):
    product, reference = _paired_block_gradient(recipe)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return tuple((rng.normal(size=(512, 512)) * np.exp2(np.arange(512) // stride)).astype(jnp.bfloat16)
                     for stride in (128, 64))

    assert_as_exact(jax.jit(product), jax.jit(reference), draw, f"a paired {recipe} grouped gradient",
                    seeds=SEEDS, truth_fn=functools.partial(reference, wide=jnp.float64))


def mxfp8_pair_holds_check_1_on_blackwell(tile: tiling.Tiles = MX_PAIRS["128 x 64, two turns"]):
    """An MXFP8 product pinned on the pair at `tile` (`MX_PAIRS`) against its decoded operands' product
    (tests/test_gpu_gemm.py's cell): the rows' 128-row blocks drawn at magnitudes that differ between the
    pair's two CTAs, and the matrix's columns at magnitudes that differ every 64 columns, so every CTA's own
    rows' scales and each tile of rows of the matrix's scales it holds whole count
    (`mosaic_sm100.PairedScaleRing`, row 16506)."""
    from dew.nn.kernels import formats, grouped_quantized

    rows, depth, width = 1024, 512, 512
    blocks = np.asarray([rows // 128], np.int32)  # formed on no device: a GPU tier prepare computes on none

    def draw(seed):
        rng = np.random.default_rng(seed)
        row_scale = 2.0 ** (3 * (np.arange(rows) // 128 % 4) - 4)[:, None]
        column_scale = 2.0 ** (2 * (np.arange(width) // 64 % 4) - 3)[None, :]
        return ((rng.normal(size=(rows, depth)) * row_scale).astype(jnp.bfloat16),
                (rng.normal(size=(depth, width)) * column_scale / np.sqrt(depth)).astype(jnp.bfloat16))

    def quantized(x, w):
        return formats.MxFp8.quantized(x), formats.MxFp8.quantized(w[None], transpose=True)

    def paired(x, w):
        with generation.chosen(mxfp8="mosaic"), tuning.pinned({grouped_quantized.MosaicMxGmm: tile}):
            return gemm.mxfp8_product(*quantized(x, w), blocks, out_dtype=jnp.bfloat16)

    def decoded(x, w, wide=jnp.float32):
        lhs, matrix = quantized(x, w)
        product = jnp.dot(lhs.decoded(wide), matrix.decoded(wide)[0].T, precision=jax.lax.Precision.HIGHEST)
        return product if wide == jnp.float64 else product.astype(jnp.bfloat16)

    assert_as_exact(jax.jit(paired), jax.jit(decoded), draw, "the pair's MXFP8 product on Blackwell",
                    seeds=SEEDS, truth_fn=functools.partial(decoded, wide=jnp.float64))


PARTIALS = ((1024, 488, 512, False), (1024, 488, 512, True), (1000, 488, 488, True))
"""Dense products (rows, depth, width, the matrix lying `[width, depth]`) no pair's tile divides: a depth
past whole steps, and rows and a width past whole tiles, each row whole 16 bytes, so they run partial."""


def _paired(transposed: bool):
    """A dense bf16 product at the pinned pair's tile (`PAIRED`)."""
    def product(x, w):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: PAIRED}):
            return gemm.gemm(x, w, None, transpose_rhs=transposed, out_dtype=jnp.bfloat16)
    return product


def a_pairs_partial_extents_hold_check_1_on_blackwell(rows, depth, width, transposed):
    """`_paired` on extents no tile divides (`PARTIALS`): loads past the call zero-filled, stores
    past it dropped (tests/test_gpu_gemm.py's cells)."""
    matrix = (width, depth) if transposed else (depth, width)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (rng.normal(size=(rows, depth)).astype(jnp.bfloat16),
                (rng.normal(size=matrix) / np.sqrt(depth)).astype(jnp.bfloat16))
    def plain(*, truth: bool = False):
        def run(x, w):
            wide = jnp.promote_types(x.dtype, jnp.float32)
            out = jnp.dot(x, w.T if transposed else w, preferred_element_type=wide)
            return out.astype(jnp.float64 if truth else jnp.bfloat16)
        return run

    assert_as_exact(jax.jit(_paired(transposed)), jax.jit(plain()), draw,
                    f"a pair's partial extents {rows}x{depth}x{width}{' transposed' if transposed else ''}",
                    seeds=SEEDS, truth_fn=plain(truth=True))


@ColumnLocal
def _gated(gate, up):
    """A gated MLP's SwiGLU of its two accumulators, entrywise (declared column-local, as
    `activations.gated_hook` is)."""
    return jax.nn.silu(gate) * up


def _side_by_side(tile):
    """The 9B attention's q, k and v projections side by side (`gemm.gemm`'s `beside`: 4096 rows of 4096
    into 8192, 1024 and 1024), pinned at `tile`."""
    def product(x, q, k, v):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
            return gemm.gemm(x, q, None, beside=(k, v), out_dtype=jnp.bfloat16)

    return product, (jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16),
                     *(jax.ShapeDtypeStruct((4096, width), jnp.bfloat16) for width in (8192, 1024, 1024)))


def _gated_product(tile, hook=_gated):
    """The 4B's gated MLP as one paired product (gate and up over 12,288 rows of 2560, 9216 wide, SwiGLU in
    the epilogue, `hook`, bf16 out), pinned at `tile`."""
    def product(x, gate, up):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
            return gemm.gemm(x, gate, None, paired=up, epilogue=Hook(hook), out_dtype=jnp.bfloat16)

    shapes = (jax.ShapeDtypeStruct((12288, 2560), jnp.bfloat16),
              *(jax.ShapeDtypeStruct((2560, 9216), jnp.bfloat16) for _ in range(2)))
    return product, shapes


@INTERPRETS
def test_a_dense_gated_mlp_read_out_half_a_chunk_at_a_time_is_as_exact_as_its_plain_program():
    """`pricing.hook_stagings`: two tiles sharing tcgen05's 64-column chunk.
    The 4B's column-local SwiGLU holding a chunk of both accumulators."""
    tile = dataclasses.replace(TILE, block_n=128)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(256, 256)), jnp.bfloat16),
                *(jnp.asarray(rng.normal(size=(256, 256)) / 16, jnp.bfloat16) for _ in range(2)))

    def launched(x, gate, up):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
            return gemm.gemm(x, gate, None, paired=up, epilogue=Hook(_gated), out_dtype=jnp.bfloat16,
                             interpret_on_cpu=True)

    def plain(*, truth: bool = False):
        def run(x, gate, up):
            wide = jnp.float64 if truth else jnp.float32
            products = (jnp.dot(x.astype(wide), matrix.astype(wide)) for matrix in (gate, up))
            out = _gated(*products)
            return out.astype(jnp.float64 if truth else jnp.bfloat16)
        return run

    with generation.assumed("sm100"):
        assert_as_exact(jax.jit(launched), jax.jit(plain()), draw,
                        "a gated MLP read out 32 columns at a time", seeds=SEEDS, truth_fn=plain(truth=True))


def _swiglu_pulled(acc, gate, up, wide=jnp.float32):
    """A SwiGLU's pullback through the product's rows' cotangent `acc` (rounded to bf16 first, as its stored
    product is), its gate's and up's cotangents in bf16 (`_pulled_sides`' form), computed in `wide`."""
    d = acc.astype(jnp.bfloat16).astype(wide)
    g, u = gate.astype(wide), up.astype(wide)
    s = jax.nn.sigmoid(g)
    return (d * u * s * (1 + g * (1 - s))).astype(jnp.bfloat16), (d * g * s).astype(jnp.bfloat16)


def _gate_pulled(acc, gate, wide=None):
    """A gated product's pullback through its rows' cotangent `acc` beside its gate's side tile: its two
    cotangents in bf16, `acc` rounded to bf16 first as its stored product is, computed in fp32; with `wide`
    (a float64 truth's), its formula in `wide` throughout, no rounding."""
    rounded = wide is None
    wide = jnp.float32 if rounded else wide
    d = (acc.astype(jnp.bfloat16) if rounded else acc).astype(wide)
    s = jax.nn.sigmoid(gate.astype(wide))
    out = jnp.bfloat16 if rounded else wide
    return (d * s).astype(out), (d * (1 - s)).astype(out)


def _rolled_product(tile, width: int, *, interpret: bool = False):
    """A grouped product of 256 rows of 128 by a `width`-wide matrix on tcgen05 at `tile`, its epilogue a
    gated pullback of one side tile and two outputs (`_gate_pulled`), copied a read-out chunk at a time: the
    function and its operands' shapes."""
    sizes = jnp.asarray([256], jnp.int32)

    def run(x, w, gate):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
            return gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16,) * 2,
                             epilogue=Hook(_gate_pulled, (Side(gate, ("rows", "columns")),)),
                             interpret_on_cpu=interpret)

    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    return run, (shaped((256, 128)), shaped((1, 128, width)), shaped((256, width)))


@pytest.mark.parametrize("width", [128, 192], ids=["two chunks", "three chunks"])
def test_a_tcgen05_epilogues_chunks_run_in_a_loop_as_one_chunks_program(width):
    """A tcgen05 launch's epilogue of a side tile and two outputs (a gated product's pullback) read out of a
    `width`-column tile a 64-column chunk at a time, its side copied as each chunk is read: its chunks run in
    a loop (`Issuer.rolled_chunks`), its kernel holding one chunk's program, as a 64-column tile's does,
    where unrolled it held each chunk's (a B300's gated pullback, 11K instructions so, stalled on fetching
    them ten times as long as it issued: row 17762); three chunks over two store buffers each wait their own
    place's count (`stores.buffer_waits`: 0, 2 and 1); interpreted on a B200, as exact as its program against
    float64 (check 1)."""
    from dew.nn import programs

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(256, 128)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(1, 128, width)) / 16, jnp.bfloat16),
                jnp.asarray(rng.normal(size=(256, width)), jnp.bfloat16))

    def plain(*, truth: bool = False):
        def run(x, w, gate):
            wide = jnp.float64 if truth else jnp.float32
            return _gate_pulled(jnp.dot(x.astype(wide), w[0].astype(wide)), gate, wide if truth else None)
        return run

    def logistics(tile) -> int:
        run, _ = _rolled_product(tile, width, interpret=True)
        closed = jax.make_jaxpr(run)(*draw(0))
        return sum(eqn.primitive is jax.lax.logistic_p for eqn in programs.equations(closed.jaxpr))

    tile = tiling.Tiles(128, width, 64, 2, 1, family='tcgen05')
    with generation.assumed("sm100"):
        rolled, one = logistics(tile), logistics(dataclasses.replace(tile, block_n=64))
        assert rolled == one > 0, (rolled, one)
        launched, _ = _rolled_product(tile, width, interpret=True)
        assert_as_exact(jax.jit(launched), jax.jit(plain()), draw, "an epilogue's chunks in a loop",
                        seeds=SEEDS, truth_fn=plain(truth=True))


@COMPILES_ON_CPU
@pytest.mark.parametrize('weighted', [False, True], ids=['two accumulators', 'with column weights'])
def test_two_paired_programs_read_out_narrow_share_a_b200s_registers(weighted):
    """Two resident programs of a gated pair, beside their producers, each reading its accumulators (and a
    column weight's slice) out of tensor memory 32 columns at a time at 128 x 64: the register model holds
    each accumulator at the 32 columns its consumer loads, not the issuer's 64-column chunk, so it admits the
    tile its assembly fits spill-free under the producer's cap (row 14311)."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures
    from test_gemm_paired import swiglu

    from dew.nn.kernels.templates import resources

    producer = 64 if weighted else 80
    tile = dataclasses.replace(TILE, block_n=64, stages=2, staging=(32, 2), programs=2,
                               producers=resources.Producers().held({'dew_gmm': producer}))

    def inputs():
        product, shapes = _gated_product(tile, ColumnLocal(swiglu))
        if not weighted:
            return product, shapes

        def product_weighted(x, gate, up, weight):
            def finish(g, u, w):
                return swiglu(g, u) * w
            with generation.chosen(grouped_matmul='mosaic'), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
                return gemm.gemm(x, gate, None, paired=up, out_dtype=jnp.bfloat16,
                                 epilogue=Hook(ColumnLocal(finish), (Side(weight, ('columns',)),)))
        return product_weighted, (*shapes, jax.ShapeDtypeStruct((shapes[1].shape[1],), jnp.float32))

    record, = compile_mosaic_kernels([support.KernelCase('two resident narrow read-outs', inputs)], 'sm100')
    assert not mosaic_failures([record]), mosaic_failures([record])
    kernel, = record['kernels']
    named = kernel['kernel'].split('__')[0]
    assert (named, kernel['decreased'], kernel['raised']) == ('dew_gmm', producer, 256 - producer), kernel


def test_a_tile_is_balanced_at_the_widest_width_the_calls_tile_takes():
    """`derivation._best_width`: an exactly summed tcgen05 call's 256 columns offer no tile (its turns and
    running sums three times its columns of tensor memory, past a CTA's); a balance read against those
    256 read the 128-column tile as unbalanced, risking a narrower tile at more programs (row 15674)."""
    from dew.nn.kernels.templates.gemm import derivation

    tiles = {block_n: tiling.Tiles(128, block_n, 64, 6, 1, family="tcgen05") for block_n in (128, 64)}

    def held_tile(block_n, held_rows, ceiling=None):
        del held_rows, ceiling
        return tiles.get(block_n), block_n in tiles

    prices = {128: (1.0, 0.0), 64: (1.5, 0.0)}
    widths = [(256, 128), (128, 128), (64, 128)]
    assert derivation._best_width(widths, held_tile, 128, price_of=lambda tile: prices[tile.block_n]) == (
        tiles[128], True)
    assert derivation._best_width(widths, held_tile, 128, price_of=lambda tile: None) == (tiles[128], True)


@pytest.mark.parametrize("target", ["sm100", "sm103"])
def test_a_qkv_input_gradient_chains_its_products_on_tcgen05(target):
    """`chained.replay_tile`, its columns narrowed four ways, whole 64-column units: 256 columns, which
    tcgen05's accumulators in tensor memory hold (row 15420: its derivation bounded them by a thread's
    registers, offered no such tile, and the chain fell to mma.sync)."""
    rows, hidden, widths = 4096, 4096, (4096, 1024, 1024)
    x = jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16)
    matrices = [jax.ShapeDtypeStruct((hidden, width), jnp.bfloat16) for width in widths]
    cotangents = [jax.ShapeDtypeStruct((rows, width), jnp.bfloat16) for width in widths]

    def gradient(x, wq, wk, wv, dq, dk, dv):
        def projected(x, wq, wk, wv):
            return gemm.gemm(x, wq, beside=(wk, wv), out_dtype=x.dtype)

        return jax.vjp(projected, x, wq, wk, wv)[1]((dq, dk, dv))

    with generation.assumed(target), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.eval_shape(gradient, x, *matrices, *cotangents)
    chained = [observed.config for observed in launches
               if observed.arguments.arguments.get("chained") and isinstance(observed.config, tiling.Tiles)]
    assert [config.family for config in chained] == ["tcgen05"], chained
    # Its forward, q, k and v side by side, on the pair (`beside.refusal`'s `pairs`, row 15424); its kernel
    # gradients, the cotangents side by side, on no pair (`Beside.gradients` refuses it, row 16213).
    side_by_side = {(type(observed.op), config.family) for observed in launches
                    if observed.arguments.arguments.get("beside") and isinstance(config := observed.config,
                                                                                tiling.Tiles)}
    assert (grouped_matmul.MosaicGmm, "tcgen05.pair") in side_by_side, side_by_side
    assert (grouped_matmul.MosaicTgmm, "tcgen05.pair") not in side_by_side, side_by_side


def test_a_launch_walking_a_fixed_wave_of_programs_takes_no_claimed_tile():
    """A claimed tile (`Tiles.claimed`) is taken only by a launch scheduling its claims through its grid and
    `persist` (`mosaic_gpu.gmm`'s): a grouped forward's, as it takes the tile unclaimed; never a kernel
    gradient's or a symmetric product's, each a fixed wave of programs (`mosaic_tgmm.tgmm`, `syrk.syrk`),
    which took a claimed tile's budget and launched it unclaimed."""
    from dew.nn.kernels.templates.gemm import syrk

    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    forward, gradient = grouped_matmul.MosaicGmm(), grouped_matmul.MosaicTgmm()
    taken = []
    with generation.assumed("sm100"):
        target = generation.gpu_target()
        for op, bound in ((forward, forward.bind(bf16((4096, 4096)), bf16((1, 4096, 4096)), sizes,
                                                 out_dtype="float32", trans_rhs=False, interpret=False)),
                          # Dense, its rows' stage read as loaded: no stage a role rewrites, which a claim
                          # refuses apart.
                          (gradient, gradient.bind(bf16((4096, 4096)), bf16((4096, 4096)), sizes, (),
                                                   out_dtype="float32", interpret=False, dense=True)),
                          (syrk.MOSAIC_SYRK, syrk.MOSAIC_SYRK.bind(bf16((1, 4096, 4096)), None,
                                                                  transpose=False, out_dtype="bfloat16",
                                                                  interpret=False))):
            tile = dataclasses.replace(op.derived(bound, target), cluster=1, splits=1, pingpong=False,
                                       family="tcgen05")
            taken.append((op.candidate(bound, tile, target),
                          op.candidate(bound, dataclasses.replace(tile, claimed=True), target)))
    assert taken == [(True, True), (True, False), (True, False)], taken


@INTERPRETS
@pytest.mark.parametrize("saved", [False, True], ids=["formed again", "saved"])
def test_a_narrowed_products_epilogue_reads_each_run_of_its_side_at_its_own_columns(saved):
    """A four-stream hyper-connection's read (`_streams_read`) interpreted as a B200's, at a 128-column tile
    (two of tcgen05's 64-column read-outs, each every stream's 16-column run) and its derived one: its read,
    and the gradients of its rows, gates and streams, XLA's program of it (`sides.rows`: each stream its
    slice) to a bf16 rounding, the streams read where they lie. Values small multiples of powers of two, so
    each product is exact in any order: two programs' sigmoids alone may round apart (one of a gradient's
    131,072 entries a bf16 ulp apart), where a run or column read wrongly moves an entry by its own size.
    `saved`: its product rounded first and kept, the reverse reading the kept rounding (`Narrowed.saved`)."""
    from dew.nn.kernels.templates.gemm import wide

    rng = np.random.default_rng(16710)
    x = jnp.asarray(rng.integers(-2, 3, (256, 256)), jnp.bfloat16)
    gates = [jnp.asarray(rng.integers(-2, 3, (256, 128)) / 64, jnp.bfloat16) for _ in range(4)]
    streams = jnp.asarray(rng.normal(size=(256, 4, 128)), jnp.bfloat16)
    operands = (x, wide.interleaved(*gates), streams)
    cotangent = jnp.asarray(rng.normal(size=(256, 128)), jnp.float32)

    def run(tile, kernel, single=True):
        product, _ = _streams_read(tile, rows=256, width=128, interpret=True, kernel=kernel, single=single,
                                   saved=saved)

        def loss(*operands):
            out = product(*operands)
            return jnp.sum(out.astype(jnp.float32) * cotangent), out

        with generation.assumed("sm100"), tuning.seen() as seen:
            (_, out), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True))(*operands)
        launched = [each for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)]
        return [np.asarray(each, np.float32) for each in (out, *grads)], launched

    want, _ = run(None, "xla")
    # Its one output asked for as a tuple of one at the pinned tile, as one at the derived (`gemm.gemm`'s
    # `formed_alone`: the epilogue's form either way).
    # Saved, its rounded product's staging beside the read's leaves a 128 x 128 tile three stages.
    pinned = dataclasses.replace(TILE, stages=3) if saved else TILE
    for tile, single in ((pinned, False), (None, True)):
        got, launched = run(tile, "mosaic", single)
        assert launched, tile
        for each, expected in zip(got, want, strict=True):
            assert_within_roundings(each, expected, roundings=2, dtype=jnp.bfloat16)
