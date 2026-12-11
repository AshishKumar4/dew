"""`gemm.fp8_codes_product` on GPUs without FP8 products (row 8548): codes converted exactly into
bfloat16 as an A100's stages do; XLA's the default until a receipt; spill-free on compile-only sm80."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import assert_as_exact

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.gemm import tiling

FORMATS = {"e4m3": jnp.float8_e4m3fn, "e5m2": jnp.float8_e5m2}
ROWS, DEPTH, WIDTH, SKINNY = 72, 200, 136, 8
"""A product's rows, depth and width, none a whole tile: the depth and width padded with zero codes to whole
steps (`converted.STEP`), the rows a partial tile's."""


def _operands(name: str, seed: int, rows: int = ROWS) -> tuple[np.ndarray, np.ndarray]:
    """A step's codes and a frozen site's codes, each a normal draw cast to the format (NumPy's: a GPU
    tier's prepare computes on no device)."""
    rng = np.random.default_rng(seed)
    dtype = FORMATS[name]
    return (rng.normal(size=(rows, DEPTH)).astype(dtype), rng.normal(size=(WIDTH, DEPTH)).astype(dtype))


def _product(kernel: str, lhs, rhs, *, interpret_on_cpu: bool) -> jax.Array:
    with generation.chosen(grouped_matmul=kernel):
        return gemm.fp8_codes_product(lhs, rhs, out_dtype=jnp.float32, interpret_on_cpu=interpret_on_cpu)


ORIENTATIONS = {
    "unswapped": tiling.Tiles(64, 64, 64, 4, 2, warpgroups=1, family="mma.sync", programs=2),
    "swapped": tiling.Tiles(64, 32, 64, 4, 1, warpgroups=1, family="mma.sync", programs=2, swapped=True),
}
"""Converting launch's two A100 forms (row 5387), pinned to run by name: codes converted a stage at a
time, or a decode's as the products' rows, each consumer its own (`MosaicConvertedGmm._swapped`)."""


def an_fp8_codes_product_through_the_converting_template_is_on_par(name: str, interpret_on_cpu: bool = False,
                                                                   orientation: str = "unswapped") -> None:
    """On an A100, `converted.MosaicConvertedGmm` converting FP8 codes exactly into bfloat16 before its
    products read them, against XLA's widened product (check 1); rows a partial tile's or a decode's"""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates.gemm import converted

    tile = ORIENTATIONS[orientation]
    rows = SKINNY if tile.swapped else ROWS

    def truth(lhs, rhs):
        return jnp.asarray(lhs, jnp.float64) @ jnp.asarray(rhs, jnp.float64).T

    with generation.routes() as routes, tuning.pinned({converted.MosaicConvertedGmm: tile}):
        assert_as_exact(jax.jit(functools.partial(_product, "mosaic", interpret_on_cpu=interpret_on_cpu)),
                        jax.jit(functools.partial(_product, "xla", interpret_on_cpu=interpret_on_cpu)),
                        functools.partial(_operands, name, rows=rows),
                        f"fp8 codes product {name} {orientation}", seeds=8, truth_fn=truth)
    assert ("grouped_matmul", "mosaic") in {(route.choice, route.kernel) for route in routes}


