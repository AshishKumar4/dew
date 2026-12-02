"""A GEMM split into runs over its depth (`Tiles.splits`, `mosaic_gpu.gmm`): its merged partials hold
what its serial walk holds wherever the serial walk stays finite (row 13740), interpreted."""

import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS

from dew.nn.kernels import grouped_launch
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
