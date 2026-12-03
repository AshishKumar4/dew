"""A dense GEMM split into runs over its depth (`Tiles.splits`, `mosaic_gpu.gmm`): the derivation's split
of a decode product, its runs walked and summed once, and its merged partials what its serial walk holds
wherever the serial walk stays finite (row 13740)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS

from dew.nn.kernels import generation, grouped_launch, grouped_matmul
from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling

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


def _product(x: np.ndarray, w: np.ndarray, family: str, *, splits: int) -> np.ndarray:
    """`x @ w[0]` in bfloat16 by `mosaic_gpu.gmm`, dense, at a 64 x 64 tile of `STEP`-deep steps split into
    `splits` runs, interpreted, its sums fp32."""
    tiles = tiling.Tiles(64, 64, STEP, 2, 1, family=family, splits=splits)
    return np.asarray(mosaic_gpu.gmm(jnp.asarray(x, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16),
                                     jnp.asarray([x.shape[0]], jnp.int32), tiles=tiles, transpose_rhs=False,
                                     out_dtype=jnp.float32, multiprocessors=4,
                                     interpret=grouped_launch.INTERPRETED, dense=True))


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
