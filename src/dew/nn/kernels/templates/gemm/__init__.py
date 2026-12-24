"""The grouped GEMM template's kernels: Pallas Mosaic GPU (`mosaic_gpu`, its kernel gradient's `mosaic_tgmm`)
and TPU (`mosaic_tpu`), with the padding they lay their operands out in."""

import math
from collections.abc import Sequence

import jax
from jax import numpy as jnp

from dew.nn.kernels.grouped_rows import (
    Gather,
    as_given,
    as_groups,
    banks_shared,
    gather_rows,
    gradient_groups,
    grouped_shape,
    grouped_spec,
    layer_matrices,
    product_sizes,
    routed_group,
    routed_rows,
    rows_gathered_wide,
    rows_permuted,
    scattered,
    shares_matrix,
)
from dew.nn.kernels.templates import copies
from dew.nn.kernels.templates.axes import whole
from dew.nn.sharding import launched_whole

__all__ = [
    "Gather", "as_given", "as_groups", "banks_shared", "gather_rows", "gradient_groups", "grouped_shape",
    "grouped_spec", "layer_matrices", "product_sizes", "routed_group", "routed_rows",
    "rows_gathered_wide", "rows_permuted", "scattered", "shares_matrix", "launched_whole",
]
"""The template kernels' own reads of a grouped call's rows and groups (`grouped_rows`) and of its
operands' placement (`sharding.launched_whole`), which they import from here."""


def rows_extended(array: jax.Array, axis: int, extent: int) -> jax.Array:
    """`array` with zeros after its own along `axis` up to `extent`, where it holds fewer."""
    pad = extent - array.shape[axis]
    widths = tuple((0, pad if dim == axis else 0) for dim in range(array.ndim))
    return jnp.pad(array, widths) if pad > 0 else array


def rows_padded(array: jax.Array, axis: int, multiple: int) -> jax.Array:
    """`array` with zeros after its own along `axis` up to a multiple of `multiple`: the row blocks a
    kernel's loads or its group metadata tile by."""
    return rows_extended(array, axis, whole(array.shape[axis], multiple))


def sides_padded(sides: Sequence[jax.Array], axes_of: Sequence[tuple[str, ...]], multiple: int, *,
                 along: str = 'rows') -> tuple[jax.Array, ...]:
    """Each side operand (a prologue's or an epilogue's, `axes_of` naming each one's dimensions by the
    launch axis it follows) padded along the dimension that follows `along` to a multiple of `multiple`, as
    the operand it follows is; one that follows no `along` as it is."""
    return tuple(rows_padded(side, axes.index(along), multiple) if along in axes else side
                 for side, axes in zip(sides, axes_of, strict=True))


def sides_extended(sides: Sequence[jax.Array], axes_of: Sequence[tuple[str, ...]],
                   extent: int) -> tuple[jax.Array, ...]:
    """Each side operand (`sides_padded`'s) extended with zeros along the dimension that follows the rows to
    `extent`, as the rows are, or past it to the fewest rows whose strides a TMA copy of it takes
    (`strided_rows`); one that follows no rows as it is. One array several sides read (a `runs` side's runs,
    `axes.run_axis`) extended once, each of them reading that one."""
    extended: dict[tuple[int, int], jax.Array] = {}
    for side, axes in zip(sides, axes_of, strict=True):
        if 'rows' in axes and (key := (id(side), axes.index('rows'))) not in extended:
            extended[key] = rows_extended(side, key[1], strided_rows(side, key[1], extent))
    return tuple(extended[(id(side), axes.index('rows'))] if 'rows' in axes else side
                 for side, axes in zip(sides, axes_of, strict=True))


def strided_rows(side: jax.Array, axis: int, extent: int) -> int:
    """The fewest rows, `extent` at least, `side` takes along `axis` (its rows) for a TMA copy of it to
    read it: every stride before its rows' a whole `copies.ROW_BYTES` (the toolkit's copy legality), each a
    multiple of the rows' count times the bits of a row's dimensions past them. Unpadded, a
    uint8 side of 128 columns by a decode's 8 rows, its rows its minor axis, held at those rows, had an
    8-byte stride, which the copy refused, where the schedule's extent of 64 rows had padded it whole."""
    if axis == 0:
        return extent
    unit = 8 * copies.ROW_BYTES
    row_bits = math.prod(side.shape[axis + 1:]) * jax.dtypes.itemsize_bits(side.dtype)
    return whole(extent, unit // math.gcd(unit, row_bits))
