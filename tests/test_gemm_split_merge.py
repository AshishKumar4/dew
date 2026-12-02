"""A dense GEMM split into runs over its depth (`Tiles.splits`, `mosaic_gpu.gmm`): the derivation's split
of a decode product, its runs walked and summed once, and its merged partials what its serial walk holds
wherever the serial walk stays finite (row 13740)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS, runs
from reference_error import assert_as_exact

from dew.nn.kernels import gemm, generation, grouped_launch, grouped_matmul, tuning
from dew.nn.kernels.templates.gemm import mosaic_gpu, pricing, tiling

SEEDS = 8
"""Check 1's draws."""

COOPERATIVE = tiling.Tiles(128, 128, 64, 3, 1, warpgroups=2, family='wgmma')
"""A Hopper tile its two consumers share, each half its rows."""

STEP = 256
"""The pinned tile's step depth."""

P = 2.0 ** 127

SUMS = {
    0: ((P, 0, 0, -P, -P, 0), -P),
    1: ((2.0 ** 30, 0, 0, -(2.0 ** 30), 1, 0), 0.0),
    2: ((P, P, 0, -P, 0, 0), np.inf),
    3: ((1, 2, 3, 0, 0, 0), 6.0),
    4: ((P, 0, 0, P, -P, 0), P),
    64: ((2.0 ** 30, 0, 0, -(2.0 ** 30), 1, 0), 0.0),
    128: ((P, -(2.0 ** 103), 0, -(2.0 ** 102), P, -(2.0 ** 102)), np.finfo(np.float32).max),
}
"""Columns of a six-step product split into two runs of three, each its steps' exact products (one a step,
so each step's sum is exact) and its split walk's value. Column 0's second run is -2^128, -inf, where the
serial walk's -2^127 is finite; column 2's first run overflows and its sum is infinite as the serial
walk's is; column 128's runs are finite, 2^127 - 2^103 and 2^127, and their sum rounds to
infinity (the overflow's midpoint, to even) where the serial walk ends on fp32's largest, 2^128 - 2^104: each
the serial walk's (row 13740). Every finite sum is the runs': a cancellation, 2^30, 0, -2^30, 1, its 0 (the
second run's -2^30 + 1 rounds to -2^30) where the serial walk's is 1, beside the overflow (column 1) and in
a tile no run flags (column 64); and 2^127, 0, 0, 2^127, -2^127 its 2^127 where the serial walk's is
infinite (column 4)."""


@INTERPRETS
@pytest.mark.parametrize("family", ["mma.sync", "wgmma"])
def test_a_split_product_is_finite_where_its_serial_walk_is(family):
    """Interpreted, a product split into runs at a pinned tile (`SUMS`): each entry its runs' merged sum where
    that is finite, else the serial walk's."""
    rows, width = 64, 192
    x = np.zeros((rows, 6 * STEP), np.float32)
    x[:, ::STEP] = 1.0
    w = np.zeros((1, 6 * STEP, width), np.float32)
    for column, (products, _) in SUMS.items():
        w[0, ::STEP, column] = products
    split = _product(x, w, family, splits=2)
    expected = np.zeros((rows, width), np.float32)
    for column, (_, value) in SUMS.items():
        expected[:, column] = value
    np.testing.assert_array_equal(split, expected)


@INTERPRETS
def test_ten_runs_whose_rounded_merge_overflows_are_finite():
    """Interpreted, ten runs of five steps, each run's exact sum q * 2^101 (q = 13,421,772: its first step
    (q - 4) * 2^101 of three bf16 products, then 2^101 four times): ten times it is fp32's largest exactly,
    so the merge's rounded running sum reaches the overflow's midpoint and rounds to infinity, where the
    serial walk rounds away the later runs' 2^101s and ends on 134,217,680 * 2^101 (row 13740): the split's
    value, each fp32 dot added to the running sum a step at a time (mma.sync's walk; each step's exact)."""
    unit, rows = 2.0 ** 101, 64
    x = np.zeros((rows, 50 * STEP), np.float32)
    w = np.zeros((1, 50 * STEP, 64), np.float32)
    for run in range(10):
        first = 5 * run * STEP
        x[:, first:first + 3] = 1.0
        w[0, first:first + 3, 0] = (0xCC0000 * unit, 0xCC00 * unit, 0xC8 * unit)
        for step in range(1, 5):
            x[:, first + step * STEP] = 1.0
            w[0, first + step * STEP, 0] = unit
    split = _product(x, w, "mma.sync", splits=10)
    np.testing.assert_array_equal(split[:, 0], np.full(rows, 134_217_680 * unit, np.float32))


def _product(x: np.ndarray, w: np.ndarray, family: str, *, splits: int) -> np.ndarray:
    """`x @ w[0]` in bfloat16 by `mosaic_gpu.gmm`, dense, at a 64 x 64 tile of `STEP`-deep steps split into
    `splits` runs, interpreted, its sums fp32."""
    tiles = tiling.Tiles(64, 64, STEP, 2, 1, family=family, splits=splits)
    return np.asarray(mosaic_gpu.gmm(jnp.asarray(x, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16),
                                     jnp.asarray([x.shape[0]], jnp.int32), tiles=tiles, transpose_rhs=False,
                                     out_dtype=jnp.float32, multiprocessors=4,
                                     interpret=grouped_launch.INTERPRETED, dense=True))


@pytest.mark.parametrize("transpose_rhs", [False, True])
@pytest.mark.parametrize("rows", [1, 8, 32])
def test_an_amperes_decode_product_splits_its_depth_over_the_wave(rows, transpose_rhs):
    """An A100 decode step's dense product over a 2048 x 2048 matrix (row 483's input gradient), the matrix
    lying either way, derives a legal tile, swapped or not as its walk prices, whose depth splits until its
    programs fill most of the wave (`pricing.best_splits` pricing the matrix's stream): its steps priced
    at their MMA alone, it walked 12 programs on 108 multiprocessors at 2.8-3.0x XLA's time (M-NS-12)."""
    launch = grouped_matmul.MosaicGmm()
    bound = launch.bind(jax.ShapeDtypeStruct((rows, 2048), jnp.bfloat16),
                        jax.ShapeDtypeStruct((1, 2048, 2048), jnp.bfloat16),
                        jax.ShapeDtypeStruct((1,), jnp.int32), out_dtype="bfloat16", trans_rhs=transpose_rhs,
                        interpret=False, dense=True)
    with generation.assumed("sm80"):
        target = generation.gpu_target()
        tile = launch.derived(bound, target)
        assert tile is not None and launch.legal(bound, tile, target), tile
    # Its output tiles: swapped, the matrix's rows by the call's; else the call's rows by the matrix's.
    rows_of, columns_of = (2048, rows) if tile.swapped else (rows, 2048)
    programs = -(-rows_of // tile.block_m) * -(-columns_of // tile.block_n) * tile.splits
    assert programs >= target.multiprocessors // 2, (tile, programs)


@runs("sm90")
def test_a_hoppers_split_decode_product_holds_check_1():
    """An H100's dense product of a decode step's 4 rows pinned at an unswapped tile whose depth splits in
    four (`Tiles.splits`, its fp32 partials summed after), interpreted: on par with the plain program from
    float64 truth over the draws (check 1)."""
    rows, depth, width = 4, 1024, 512

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(rows, depth)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(depth, width)) / 16, jnp.bfloat16))

    def dew(x, w):
        return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16, interpret_on_cpu=True)

    def plain(x, w, wide=jnp.float32, out=jnp.bfloat16):
        return jnp.dot(x.astype(wide), w.astype(wide)).astype(out)

    split = tiling.Tiles(64, 256, 64, 2, 2, warpgroups=1, family="wgmma", splits=4)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), \
            tuning.pinned({grouped_matmul.MosaicGmm: split}):
        assert_as_exact(dew, jax.jit(plain), draw, f"split {rows}x{depth}x{width}", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64, out=jnp.float64))


@INTERPRETS
def test_a_dense_depth_split_whose_last_wave_would_balance_walks_its_runs():
    """A dense product split in two (`Tiles.splits`) on the Hopper part of 8 multiprocessors whose last wave
    of 11 output tiles a balanced tail takes unsplit (`pricing.balanced_tail`, its hand-off unmeasured):
    the split walks its runs, each into its own slice of the partials (no tail beside it, which left the
    runs unscheduled and stored a run's slices through a 2-D store), and over small integers sums bitwise
    the unsplit launch's."""
    rows, depth, width = 1408, 128, 128
    target = dataclasses.replace(generation.gpu_target("sm90"), multiprocessors=8, measured={})
    grid = (-(-rows // COOPERATIVE.block_m), width // COOPERATIVE.block_n)
    assert pricing.balanced_tail(COOPERATIVE, grid, depth // COOPERATIVE.block_k, (2, 2), target,
                                    8) is not None
    keys = jax.random.split(jax.random.key(6))
    x = jax.random.randint(keys[0], (rows, depth), -3, 4).astype(jnp.bfloat16)
    w = jax.random.randint(keys[1], (depth, width), -3, 4).astype(jnp.bfloat16)

    def dew(splits):
        return mosaic_gpu.gmm(x, w[None], jnp.asarray([rows], jnp.int32),
                              tiles=dataclasses.replace(COOPERATIVE, splits=splits), transpose_rhs=False,
                              out_dtype=jnp.bfloat16, multiprocessors=8, interpret=grouped_launch.INTERPRETED,
                              dense=True)

    with generation.assumed(target):
        np.testing.assert_array_equal(np.asarray(dew(2), np.float32), np.asarray(dew(1), np.float32))


@INTERPRETS
@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_a_dense_products_depth_split_sums_its_partials_once(generation_name, transpose_rhs):
    """A dense product whose depth splits (`Tiles.splits`, template push piece 4) walks every tile's first run
    of steps, then every tile's second, in one launch, each run's fp32 partial its own output slice, the
    partials summed in order and rounded once: over small integers, every product and sum exact, bitwise
    the unsplit launch's, at two and three runs (the last shorter), on each family, into bf16 and exactly
    summed into fp32 (each run's exact sums, the partials added by IEEE adds); a hooked call, or a split
    leaving a run no step, is refused."""
    rows, depth, width = 136, 320, 256
    keys = jax.random.split(jax.random.key(4))
    x = jax.random.randint(keys[0], (rows, depth), -3, 4).astype(jnp.bfloat16)
    shape = (width, depth) if transpose_rhs else (depth, width)
    w = jax.random.randint(keys[1], shape, -3, 4).astype(jnp.bfloat16)
    tiles = (COOPERATIVE if generation_name == "sm90"
             else tiling.Tiles(128, 128, 64, 3, 1, family="mma.sync"))

    def dew(splits, out_dtype=jnp.bfloat16, **hooks):
        return mosaic_gpu.gmm(x, w[None], jnp.asarray([rows], jnp.int32),
                              tiles=dataclasses.replace(tiles, splits=splits), transpose_rhs=transpose_rhs,
                              out_dtype=out_dtype, multiprocessors=8, interpret=grouped_launch.INTERPRETED,
                              dense=True, exact_sums=bool(jnp.dtype(out_dtype) == jnp.float32), **hooks)

    with generation.assumed(generation_name):
        for out_dtype in (jnp.bfloat16, jnp.float32):
            whole = np.asarray(dew(1, out_dtype), np.float32)
            for splits in (2, 3):
                np.testing.assert_array_equal(np.asarray(dew(splits, out_dtype), np.float32), whole)
        for refused in ({"splits": 2, "epilogue": lambda acc: acc * 2}, {"splits": 4}):
            with pytest.raises(ValueError):
                dew(refused.pop("splits"), **refused)


def test_a_deep_dense_input_gradients_split_is_held_to_the_workspace():
    """A100 M-FS-6's deep dense input gradient (8192 x 51200 -> 5120, row 5363) and shallower ones, on an
    A100 and an H100: each derives a legal tile; its 8192 rows' fp32 partials split two ways (320 MiB) are
    past the 4 MiB workspace cuBLAS holds (row 12850), so a two-way split pinned at its tile is no legal
    tile of it, where 64 rows' (2.6 MiB) is, and compiles spill-free."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    launch = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    one = jax.ShapeDtypeStruct((1,), jnp.int32)

    def bound(rows: int, depth_k: int, width_n: int):
        return launch.bind(bf16((rows, depth_k)), bf16((1, width_n, depth_k)), one, out_dtype="bfloat16",
                           trans_rhs=True, interpret=False, dense=True)

    derived = {}
    for name in ("sm80", "sm90"):
        with generation.assumed(name):
            target = generation.gpu_target()
            for depth_k, width_n in ((51200, 5120), (4096, 4096), (24576, 4096)):
                ba = bound(8192, depth_k, width_n)
                tile = derived[name, depth_k] = launch.derived(ba, target)
                assert tile is not None and launch.legal(ba, tile, target), (name, tile)
    with generation.assumed("sm80"):
        target = generation.gpu_target()
        deep_ba = bound(8192, 51200, 5120)
        pinned = dataclasses.replace(derived["sm80", 51200], splits=2)
        assert not launch.legal(deep_ba, pinned, target)
        few_ba = bound(64, 51200, 5120)
        assert launch.legal(few_ba, pinned, target), pinned
        if generation.compile_only_gpus("sm80"):
            records = compile_mosaic_kernels(
                [KernelCase("sm80_deep_k_split_dx", lambda: launch.lowering(few_ba, pinned))], "sm80")
            for rec in records:
                assert not rec.get("error"), rec
                assert rec["kernels"], rec
                assert all(k.get("spilled") == 0 for k in rec["kernels"]), rec


def test_sm100_pair_tiles_refuse_depth_splits_in_legal_and_derivation():
    """Blackwell `tcgen05.pair` refuses `splits > 1` (`mosaic_gpu.pair_refuses`) in both `MosaicGmm.legal`
    and `MosaicTgmm.legal` even though `_ran` validates the unsplit partial tile, and underfilled dense
    `sm100` calls keep `splits == 1` on `tcgen05.pair`."""
    gmm, tgmm = grouped_matmul.MosaicGmm(), grouped_matmul.MosaicTgmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    one = jax.ShapeDtypeStruct((1,), jnp.int32)
    with generation.assumed("sm100"):
        sm100 = generation.gpu_target()
        fwd_ba = gmm.bind(bf16((512, 16384)), bf16((1, 16384, 1024)), one, out_dtype="bfloat16",
                          trans_rhs=False, interpret=False, dense=True)
        tile = gmm.derived(fwd_ba, sm100)
        assert tile is not None and gmm.legal(fwd_ba, tile, sm100), tile
        pair_tile = tiling.Tiles(128, 128, 64, 6, 4, warpgroups=1, cluster=2, family="tcgen05.pair")
        assert not gmm.legal(fwd_ba, dataclasses.replace(pair_tile, splits=3), sm100)
        if tile.family == "tcgen05.pair":
            assert tile.splits == 1, tile
        dw_ba = tgmm.bind(bf16((8192, 1024)), bf16((8192, 1024)), one, out_dtype="float32",
                          interpret=False, dense=True)
        assert not tgmm.legal(dw_ba, dataclasses.replace(pair_tile, splits=2), sm100)
        # Power-of-two tcgen05.alloc rounding: 128 acc cols + 1 block-scale ring (128 < tensor < 170)
        # allocates 256 cols/program, so 2 programs (512 <= 512) fit while 3 programs (768 > 512, vs
        # unrounded 3 * tensor <= 512) refuse on real sm100 (row 12302).
        from dew.nn.kernels.templates.gemm import pricing

        def scales() -> dict[str, tuple[tuple[int, ...], object]]:
            return {"s": ((1, 1, 32, 16), jnp.uint8)}

        t64 = tiling.Tiles(128, 64, 64, 2, 1, warpgroups=1, cluster=1, family="tcgen05", programs=2)
        fam = pricing.family_of(t64, jnp.bfloat16, sm100)
        tensor = fam.tensor_columns(64, 1) + fam.stream_tensor_columns(scales(), 2)
        assert tensor > 128 and tensor * 3 <= (sm100.tmem_columns or 0), tensor
        assert pricing.granular_tile(fam, t64, jnp.bfloat16, target=sm100, stream_blocks=scales)
        assert not pricing.granular_tile(
            fam, dataclasses.replace(t64, programs=3), jnp.bfloat16, target=sm100, stream_blocks=scales)


def test_mosaic_tgmm_split_pricing_preserves_final_output_dtype():
    """`MosaicTgmm._priced` prices split walks using each bound call's final `out_dtype` rather than fp32
    partials' width (rows 8296, 11888, 11947)."""
    launch = grouped_matmul.MosaicTgmm()
    target = generation.gpu_target("sm90")
    ba_bf16 = launch.bind(jax.ShapeDtypeStruct((8192, 128), jnp.bfloat16),
                          jax.ShapeDtypeStruct((8192, 128), jnp.bfloat16),
                          jax.ShapeDtypeStruct((1,), jnp.int32),
                          out_dtype="bfloat16", interpret=False, dense=True)
    ba_fp32 = launch.bind(jax.ShapeDtypeStruct((8192, 128), jnp.bfloat16),
                          jax.ShapeDtypeStruct((8192, 128), jnp.bfloat16),
                          jax.ShapeDtypeStruct((1,), jnp.int32),
                          out_dtype="float32", interpret=False, dense=True)
    split_tile = tiling.Tiles(64, 128, 64, 3, 1, warpgroups=1, family="wgmma", splits=2)
    with generation.assumed("sm90"):
        assert launch.legal(ba_bf16, split_tile, target) and launch.legal(ba_fp32, split_tile, target)
        w_bf16 = launch._priced(ba_bf16, split_tile, target)
        w_fp32 = launch._priced(ba_fp32, split_tile, target)
        w_partials = launch._priced(launch._partials(ba_bf16), split_tile, target)
        assert w_bf16 is not None and w_fp32 is not None and w_partials is not None
        # Its output's store at its own dtype's bytes, 2 and 4 an element: its partials' 4 (`passes`).
        assert [round(4 * walk.stored / walk.passes, 9) for walk in (w_bf16, w_fp32)] == [2, 4]
        assert w_bf16.stored < w_fp32.stored and w_bf16.stored < w_partials.stored
        assert w_bf16.seconds(split_tile.splits) < w_fp32.seconds(split_tile.splits)
