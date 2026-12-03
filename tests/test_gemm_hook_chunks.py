"""An epilogue's hook over a Hopper tile read out a chunk of columns at a time where its caller declares
it column-local (`hooks.ColumnLocal`, `pricing.hook_chunk`): its outputs staged at different widths each
fill whole buffers, and a hook reading every column of its row, undeclared, still sees them all; each
product, the template named at a pinned 128-column tile, interpreted, as exact as XLA's from float64."""


import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import gemm, generation, grouped_matmul, tuning
from dew.nn.kernels.templates.gemm import tiling
from dew.nn.kernels.templates.hooks import Hook

SEEDS = 8
ROWS, DEPTH, WIDTH = 128, 128, 128
TILE = tiling.Tiles(64, WIDTH, 64, 2, 1, warpgroups=1, family="wgmma")
"""A tile whose columns are the product's: a hook's row is the tile's row."""


def _draw(seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((ROWS, DEPTH)) / 8
    w = rng.standard_normal((DEPTH, WIDTH)) / 8
    # Each row's halves apart in size, so a row's maximum lies in its second half.
    w[:, WIDTH // 2:] *= 4
    return jnp.asarray(x, jnp.bfloat16), jnp.asarray(w, jnp.bfloat16)


def _centred(dtypes):
    """A hook reading its row's every column: each entry less its row's maximum, in `dtypes`' one."""
    def hook(acc):
        return ((acc - jnp.max(acc, axis=1, keepdims=True)).astype(dtypes[0]),)
    return hook


def _template(hook, out_dtypes):
    def run(x, w):
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
              tuning.pinned({grouped_matmul.MosaicGmm: TILE})):
            return tuple(gemm.gemm(x, w, None, epilogue=Hook(hook(out_dtypes)), out_dtype=out_dtypes[0],
                                   out_dtypes=out_dtypes, interpret_on_cpu=True))
    return run


def _reference(hook, out_dtypes, wide=jnp.float32):
    def run(x, w):
        return hook(out_dtypes)(jnp.dot(x.astype(wide), w.astype(wide), preferred_element_type=wide))
    return run


