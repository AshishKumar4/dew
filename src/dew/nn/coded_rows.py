"""A product's input rows rounded to the narrow format a quantized release declares for them, at scales
formed of the rows as the model runs (`row_format`): an expert's (`dew.nn.backbones.decoder_block.Mixture`'s
`expert_inputs`) or a Linear's (`dew.quantization.InputQuantization`, by `rows_dot_general`). A launch over
the codes themselves scales each block's fp32 sum. A product here, in whatever dtype it multiplies, computes
that exactly where a scale is a whole row's, taken on the row's sums before their one rounding, or a power of
two, whose values bfloat16 holds. A value of a block scaled by any other fp32 number is multiplied as two
parts in that dtype, twice its bits (within 2^-16 of the value in bfloat16), by one product of twice the
rows: a block's sums apart would write an output for each 128 channels."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax.typing import Dtype, PrecisionLike

from dew.nn.derivatives import contracted, surrogate
from dew.nn.fake_quant import FP8_ROWS, fp8_row_blocks, fp8_rows
from dew.nn.kernels import bits, mx_quantize
from dew.nn.precision import at_least_fp32, float32_dot_general


def row_format(name: str) -> str:
    """`name`, a format input rows round to: 'nvfp4', each row at a scale of its own
    (`bits.nvfp4_rows_coded`); 'mxfp8', a power of two for each 32 channels (`mx_quantize.coded`); or one of
    FP8 rows ('fp8_128', `fake_quant.FP8_ROWS`). Any other name is refused."""
    if name in ("nvfp4", "mxfp8") or FP8_ROWS.fullmatch(name):
        return name
    raise ValueError(f"input rows round to 'nvfp4', 'mxfp8' or an FP8 format ('fp8', 'fp8_128', "
                     f"'fp8_128_ue8m0'), not {name!r}")


class CodedRows(NamedTuple):
    """Rows `[..., depth]` rounded to a narrow format, each entry `(values + rest) * scales`: `values`, each
    code times its block's scale; `scales` `[...]`, fp32, each row's own, or None where its blocks' are all it
    has; and `rest`, what `values` in their dtype leaves of the products of the codes and fp32 scales, or None
    where it holds them."""

    values: jax.Array
    scales: jax.Array | None = None
    rest: jax.Array | None = None


def coded_rows(x: jax.Array, form: str, compute: Dtype) -> CodedRows:
    """`x` `[..., depth]`, read in `compute`, rounded to `form` (`row_format`), its values in `compute`. A
    derivative passes the rounding straight through: the rows' own, over their scales."""
    return _CODED(x.astype(compute), form)


def _coded(x: jax.Array, form: str) -> CodedRows:
    if form.startswith("fp8"):
        return _fp8(x, form)
    wide = x.astype(jnp.float32)
    if form == "mxfp8":
        return CodedRows(mx_quantize.decoded(wide, dtype=x.dtype))
    codes, blocks, scales = bits.nvfp4_rows_coded(wide)
    each = jnp.repeat(blocks.astype(jnp.float32), x.shape[-1] // blocks.shape[-1], axis=-1)
    # A row the format scales to zero is one of zeros at a scale of one, whose derivative its product keeps.
    live = scales > 0
    values = jnp.where(live[..., None], bits.decoded(codes, bits.E2M1) * each, 0)
    return CodedRows(values.astype(x.dtype), jnp.where(live, scales, 1))


def _fp8(x: jax.Array, form: str) -> CodedRows:
    depth = x.shape[-1]
    block, power = fp8_row_blocks(form, depth)
    codes, scales = fp8_rows(x, block, power_of_two=power)
    if block == depth and not power:
        return CodedRows(codes.astype(x.dtype), scales[..., 0])
    wide = codes * jnp.repeat(scales, block, axis=-1)[..., :depth]
    if power or wide.dtype == x.dtype:
        return CodedRows(wide.astype(x.dtype))
    # The part rounded off, which excess precision would find nothing of but for the barrier.
    values = jax.lax.optimization_barrier(wide.astype(x.dtype))
    return CodedRows(values, rest=(wide - values.astype(wide.dtype)).astype(x.dtype))


def _straight(form: str, primals: tuple, tangents: tuple, value: CodedRows) -> CodedRows:
    del form, primals
    (moved,) = tangents
    rest = None if value.rest is None else jnp.zeros_like(value.rest)
    if value.scales is None:
        return CodedRows(moved, None, rest)
    over = moved.astype(value.scales.dtype) / value.scales[..., None]
    return CodedRows(over.astype(moved.dtype), jnp.zeros_like(value.scales), rest)


_CODED = contracted("test_a_rounded_row_passes_its_derivatives_through")(
    surrogate(_coded, _straight, nondiff_argnums=(1,)))


def rows_dot_general(form: str, product: Callable[..., jax.Array], lhs: jax.Array, rhs: jax.Array,
                     dimension_numbers, precision: PrecisionLike = None) -> jax.Array:
    """A Linear's `product` (`dot_general`'s arguments, `lhs` contracted along its last axis alone) of its
    input rows `lhs` rounded to `form`: summed in at least fp32, each row's sums times its own scale or its
    values' two parts' sums added, then rounded once to the dtype `product` returns."""
    rounded_to = jax.eval_shape(functools.partial(product, dimension_numbers=dimension_numbers,
                                                  precision=precision), lhs, rhs).dtype
    (contracted, against), (batch, matched) = dimension_numbers
    coded = coded_rows(lhs, form, lhs.dtype)
    summed = functools.partial(float32_dot_general, precision=precision,
                               preferred_element_type=at_least_fp32(lhs.dtype))
    if coded.rest is None:
        sums = summed(coded.values, rhs, dimension_numbers)
    else:
        # Both parts by one read of `rhs`, as rows of one product.
        past, beside = (tuple(axis + 1 for axis in axes) for axes in (contracted, batch))
        parts = jnp.moveaxis(summed(jnp.stack([coded.values, coded.rest]), rhs,
                                    ((past, against), (beside, matched))), len(batch), 0)
        sums = parts[0] + parts[1]
    if coded.scales is not None:
        kept = [axis for axis in range(coded.scales.ndim) if axis not in batch]
        by = jnp.transpose(coded.scales, (*batch, *kept))
        sums = sums * by.reshape(by.shape + (1,) * (sums.ndim - by.ndim))
    return sums.astype(rounded_to)


def by_row(sums: jax.Array, scales: jax.Array) -> jax.Array:
    """A product's fp32 `sums`, each row times its input row's scale (`CodedRows.scales`)."""
    return sums * scales[:, None]
