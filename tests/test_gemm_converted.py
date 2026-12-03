"""FP8 codes' product on a GPU of no FP8 products (`gemm.fp8_codes_product`, row 8548): each code converted
exactly into bfloat16 as an A100's stages convert them, the converting launch on par with XLA's widened
product (check 1) interpreted as an A100's, its default XLA's until a receipt, and its launch compiled
spill-free for a compile-only sm80."""

from __future__ import annotations

import dataclasses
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
"""The converting launch's two forms on an A100 (row 5387), each pinned so each runs by name: its matrix's
codes converted a stage at a time, or a decode's, its codes the products' rows, each consumer converting its
own (`MosaicConvertedGmm._swapped`)."""


def an_fp8_codes_product_through_the_converting_template_is_on_par(name: str, interpret_on_cpu: bool = False,
                                                                   orientation: str = "unswapped") -> None:
    """On an A100, the product of FP8 codes through the template named in `orientation` (`ORIENTATIONS`'
    tile pinned: at a partial tile's rows unswapped, at a decode's swapped), its codes converted exactly into
    bfloat16 before its products read them (`converted.MosaicConvertedGmm`), on par with XLA's widened
    product (check 1) from float64; the routes it records name the template."""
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


def test_a_swapped_converting_tiles_stage_is_converted_once_between_its_consumers():
    """A swapped converting tile of two consumers on an A100 moves one stage of its codes through their
    conversion, each converting its own rows (`packed.ROW_CODES`), not a stage each (row 13505): its
    shared bytes a step those of a one-consumer stage's conversion beside the same tile's reads."""
    from dew.nn.kernels.templates.gemm import converted, pricing

    launch = converted.MosaicConvertedGmm()
    bound = launch.bind(converted.Codes(jax.ShapeDtypeStruct((SKINNY * 8, 256), jnp.float8_e4m3fn)),
                        converted.Codes(jax.ShapeDtypeStruct((1, 192, 256), jnp.float8_e4m3fn)),
                        jax.ShapeDtypeStruct((1,), jnp.int32), (), (), None, None, None, out_dtype="float32",
                        trans_rhs=True, interpret=True, dense=True, exact_sums=False)
    tile = dataclasses.replace(ORIENTATIONS["swapped"], block_m=128, warpgroups=2)
    itemsizes, decoded = launch._operand_bytes(bound, tile)
    assert decoded == ((2, 1), None)
    with generation.assumed("sm80"):
        family = pricing.family_of(tile, jnp.bfloat16, generation.gpu_target())
    per_step = pricing.step_shared_bytes(tile, family, itemsizes, decoded)
    twice = pricing.step_shared_bytes(tile, family, itemsizes, ((2, 2), None))
    assert per_step < twice
