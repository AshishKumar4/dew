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
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import Dtype, PrecisionLike
from jax.sharding import PartitionSpec as P

from dew.nn.derivatives import contracted, surrogate
from dew.nn.fake_quant import AMAX_FLOOR, FP8_ROWS, fp8_row_blocks, fp8_row_format, fp8_rows
from dew.nn.float_bits import largest_magnitude
from dew.nn.kernels import bits
from dew.nn.kernels.product import SCALE_DEPTH
from dew.nn.precision import SumsWide, asks_bf16, at_least_fp32, float32_dot_general

if TYPE_CHECKING:
    from dew.nn.kernels.formats import Fp8Bank


def row_format(name: str) -> str:
    """`name`, a format input rows round to: 'nvfp4', each row at a scale of its own
    (`bits.nvfp4_rows_coded`); 'mxfp8', E4M3 at a power of two for each 32 channels, the one at or above
    their largest's 448th, so none saturates (vLLM's Inkling 2 experts, `ops/mxfp8.py` at 627372b04); or one
    of FP8 rows ('fp8_128', `fake_quant.FP8_ROWS`). Any other name is refused."""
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
    """`x` `[..., depth]` rounded to `form` (`row_format`) from the dtype it comes in, its values in
    `compute`. A derivative passes the rounding straight through: the rows' own, over their scales."""
    return _CODED(x, form, jnp.dtype(compute))


def formed_in(form: str, compute: Dtype) -> Dtype:
    """The dtype an expert layer's hidden rows are formed in before they round to `compute`, which they are
    coded to `form` from: `compute`, as an FP8 release's layer takes them, or at least fp32, in which vLLM
    forms Inkling 2's activation and its routing weight and rounds the two to bfloat16 once
    (`models/inkling2/nvidia/ops/activation.py` `_situ` at 627372b04)."""
    return compute if form.startswith("fp8") else at_least_fp32(compute)


def _coded(x: jax.Array, form: str, compute: jnp.dtype) -> CodedRows:
    if form == "mxfp8":
        return _fp8(x, fp8_row_format(32, power_of_two=True), compute, floor=_LEAST)
    if form.startswith("fp8"):
        return _fp8(x, form, compute)
    # The codes decided in fp32, as the format is; their values and the rows' scales as wide as the rows.
    codes, blocks, _ = bits.nvfp4_rows_coded(x.astype(jnp.float32))
    wide = at_least_fp32(x.dtype)
    scales = largest_magnitude(x, axis=-1).astype(wide) * np.float32(1 / bits.NVFP4_ROW_SPAN)
    each = jnp.repeat(blocks.astype(wide), x.shape[-1] // blocks.shape[-1], axis=-1)
    # A row the format scales to zero is one of zeros at a scale of one, whose derivative its product keeps.
    live = scales > 0
    values = jnp.where(live[..., None], _e2m1(codes, wide) * each, 0)
    return CodedRows(values.astype(compute), jnp.where(live, scales, 1))


def _e2m1(codes: jax.Array, dtype) -> jax.Array:
    """The values of E2M1 `codes` (uint32 a code) in `dtype`, each a whole count of halves."""
    exponent, mantissa = codes >> 1 & 3, codes & 1
    halves = jnp.where(exponent == 0, mantissa, (2 + mantissa) << (jnp.maximum(exponent, 1) - 1))
    values = halves.astype(dtype) / 2
    return jnp.where(codes & 8 != 0, -values, values)


_LEAST = 448 * 2.0**-120
"""The least a block's largest magnitude counts as where its release states no floor: no real row's, and a
block of zeros divides by a scale."""


def _fp8(x: jax.Array, form: str, compute: jnp.dtype, floor: float = AMAX_FLOOR) -> CodedRows:
    depth = x.shape[-1]
    block, power = fp8_row_blocks(form, depth)
    codes, scales = fp8_rows(x, block, power_of_two=power, floor=floor)
    if block == depth and not power:
        return CodedRows(codes.astype(compute), scales[..., 0])
    wide = codes * jnp.repeat(scales, block, axis=-1)[..., :depth]
    if power or wide.dtype == compute:
        return CodedRows(wide.astype(compute))
    # The part rounded off, which excess precision would find nothing of but for the barrier.
    values = jax.lax.optimization_barrier(wide.astype(compute))
    return CodedRows(values, rest=(wide - values.astype(wide.dtype)).astype(compute))


def _straight(form: str, compute: jnp.dtype, primals: tuple, tangents: tuple, value: CodedRows) -> CodedRows:
    del form, primals
    (moved,) = tangents
    rest = None if value.rest is None else jnp.zeros_like(value.rest)
    if value.scales is None:
        return CodedRows(moved.astype(compute), None, rest)
    over = moved.astype(value.scales.dtype) / value.scales[..., None]
    return CodedRows(over.astype(compute), jnp.zeros_like(value.scales), rest)


_CODED = contracted("test_a_rounded_row_passes_its_derivatives_through")(
    surrogate(_coded, _straight, nondiff_argnums=(1, 2)))


class Sums(NamedTuple):
    """A Linear's product as rows rounded to a format take it (`sums_of`): the product `summed` in at least
    fp32, the dtype it multiplies its operands in, and the one its sums round to once scaled."""

    summed: Callable[..., jax.Array]
    multiplied: jnp.dtype
    rounded_to: jnp.dtype


def sums_of(product: Callable[..., jax.Array] | None, form: str, dtype: jnp.dtype,
            precision: PrecisionLike = None) -> Sums:
    """The `Sums` of a Linear's `product` (its `dot_general`, None for the layer's plain one) of operands in
    `dtype`, its rows rounded to `form`: rounded to `dtype`, or left as they are of a product that states them
    unrounded (`SumsWide`: a head's, an fp32 result's), at its own precision. Any other callable's arithmetic
    is its own, which no sums here stand in for, and is refused."""
    wide, narrow = at_least_fp32(dtype), jnp.dtype(jnp.bfloat16)
    if isinstance(product, SumsWide):
        return Sums(product.unrounded(), narrow if asks_bf16(product.asked) else dtype, wide)
    if product not in (None, jax.lax.dot_general, float32_dot_general):
        raise ValueError(f"a source rounds a Linear's input rows to {form!r}, and the layer's dot_general, "
                         f"{product}, states no sums of its own to scale (dew.nn.precision.SumsWide)")
    summed = functools.partial(float32_dot_general, preferred_element_type=wide)
    if asks_bf16(precision):
        algorithm = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
        return Sums(functools.partial(summed, precision=algorithm), narrow, dtype)
    return Sums(functools.partial(summed, precision=precision), dtype, dtype)


def rows_dot_general(form: str, product: Callable[..., jax.Array] | None, lhs: jax.Array, rhs: jax.Array,
                     dimension_numbers, precision: PrecisionLike = None) -> jax.Array:
    """A Linear's `product` (`lhs` contracted along its last axis alone) of its input rows `lhs` rounded to
    `form`: its sums (`sums_of`) of values the dtype it multiplies in holds, each row's times its own scale or
    its values' two parts' added, then rounded once."""
    summed, multiplied, rounded_to = sums_of(product, form, lhs.dtype, precision)
    (contracted, against), (batch, matched) = dimension_numbers
    coded = coded_rows(lhs, form, multiplied)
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


class Fp8Rows(NamedTuple):
    """Rows as a launch over FP8 codes reads them: `codes` `[rows, K]` float8_e4m3fn, zeros past the rows'
    depth to `K`, whole steps of 128, and `scales` `[K / 128, rows]`, fp32."""

    codes: jax.Array
    scales: jax.Array


def fp8_row_codes(x: jax.Array, form: str) -> Fp8Rows:
    """`x` `[rows, depth]` rounded to `form`, a format of FP8 rows (`fake_quant.FP8_ROWS`), as its codes and
    each 128-deep step's scale, its block's."""
    depth = x.shape[-1]
    steps = -(-depth // SCALE_DEPTH)
    block, power = fp8_row_blocks(form, steps * SCALE_DEPTH)
    codes, scales = fp8_rows(_to_steps(x), block, power_of_two=power)
    each = jnp.repeat(scales, block // SCALE_DEPTH, axis=-1)[:, :steps]
    return Fp8Rows(codes.astype(jnp.float8_e4m3fn), each.astype(jnp.float32).T)


def _to_steps(x: jax.Array) -> jax.Array:
    """`x` with zeros past its last axis to whole steps of 128."""
    short = -x.shape[-1] % SCALE_DEPTH
    return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, short)]) if short else x


def fp8_bank_product(x: jax.Array, rows: Fp8Rows, bank: Fp8Bank, group_sizes: jax.Array, *,
                     table: jax.Array | None = None, first: jax.Array | None = None,
                     out_dtype: Dtype | None = None) -> jax.Array:
    """Each group's rows of `x` `[tokens, depth]`, rounded to `rows` (`fp8_row_codes`), those `table` names
    where given, times its matrix of `bank` `[bank, depth, width]` from the matrix `first` on: codes by codes,
    each 128-deep step's fp32 sum times its row's and its column's scale, rounded once to `out_dtype`, `x`'s
    where none is given (`gemm.blockwise_fp8_product`), as vLLM multiplies an FP8 release. Its derivative
    passes the rows' rounding straight through, `x`'s own product in `x`'s dtype, and the bank, a checkpoint's
    codes, has none."""
    held = bank.admitted()
    # A bank read on the host holds NumPy arrays, which a loop over its steps cannot index.
    planes = jnp.asarray(held.codes), jnp.asarray(held.scales)
    return _FP8_BANK_PRODUCT(x, rows, planes, group_sizes, table, first, jnp.dtype(out_dtype or x.dtype))


def fp8_share_block(form: str, depth: int) -> int:
    """The inputs a device's share of a bank `depth` deep must hold whole: a step of the product's and a block
    of rows rounded to `form`, each under a scale."""
    block, _ = fp8_row_blocks(form, depth)
    return math.lcm(SCALE_DEPTH, block)


def fp8_linear_product(x: jax.Array, form: str, matrix: Fp8Bank, axes: tuple[str | None, ...] | None, *,
                       out_dtype: Dtype) -> jax.Array:
    """`x` `[..., depth]`, rounded to `form`'s rows, times the one `matrix` of an FP8 release's Linear, its
    logical `axes` `[depth, width]` where it declares them (`fp8_bank_product`), in `out_dtype`. Under a mesh
    each device multiplies the rows it holds by its share of the matrix, their fp32 sums added over a split
    depth before their one rounding, as the parts of the rows' gradient are over a split width. An axis that
    splits the depth and the rows both hands each device every row's share of the depth and scatters their
    sums back to the rows it held. Where a split cuts a block (`expert_shares.block_shares`), the product is
    its selector's over the whole."""
    from dew.mesh import mesh_axes, spec_axes, spec_partitions
    from dew.nn.expert_shares import block_shares, summed_shares
    from dew.nn.precision import widened
    from dew.nn.sharding import constrained, held_manual, manual_map, placed_for_map, rows_on_mesh

    compute = x.dtype
    bank = jax.tree.map(lambda plane: jnp.asarray(plane)[None], matrix)

    def product(x: jax.Array, bank: Fp8Bank, out_dtype: Dtype) -> jax.Array:
        rows = RoundedRows(x.reshape(-1, x.shape[-1]), form, compute)
        out = fp8_bank_product(rows.x, rows.codes, bank, jnp.full((1,), len(rows.x), jnp.int32),
                               out_dtype=out_dtype)
        return out.reshape(*x.shape[:-1], out.shape[-1])

    shares = block_shares(bank, (None, *(axes or (None, None))), fp8_share_block(form, x.shape[-1]))
    if shares is None:
        return product(x, bank, out_dtype)
    depth, width = shares
    held = [mesh_axes(part) for part in spec_partitions(rows_on_mesh(x), x.ndim - 1)]
    # Each dimension's axes that split nothing of the matrix, and those its partial sums scatter over.
    apart = [tuple(axis for axis in over if axis not in depth + width) for over in held]
    scattered = [tuple(axis for axis in over if axis in depth) for over in held]

    def shared(x: jax.Array, bank: Fp8Bank) -> jax.Array:
        if not depth:
            return product(x, bank, out_dtype)
        sums = product(x, bank, at_least_fp32(compute))
        for dimension, over in enumerate(scattered):
            if over:
                sums = jax.lax.psum_scatter(sums, over, scatter_dimension=dimension, tiled=True)
        left = tuple(axis for axis in depth if not any(axis in over for over in scattered))
        return summed_shares(sums, left, out_dtype).astype(out_dtype)

    entered = P(*(kept or None for kept in apart), depth or None)
    landed = P(*(kept + over or None for kept, over in zip(apart, scattered, strict=True)), width or None)
    # Placed in their own dtype, and widened where they lie: a split width leaves parts of their gradient,
    # which the map adds in fp32.
    x, = placed_for_map((entered,), (constrained(x, entered),), held_manual(spec_axes(entered)))
    return manual_map(shared, (entered, shares.placed(bank)), landed)(widened(x) if width else x, bank)


def _fp8_bank_value(x: jax.Array, rows: Fp8Rows, planes: tuple[jax.Array, jax.Array], group_sizes: jax.Array,
                    table: jax.Array | None, first: jax.Array | None, out_dtype: jnp.dtype) -> jax.Array:
    from dew.nn.kernels import gemm
    from dew.nn.sharding import launched_whole

    del x
    codes, scales = planes
    return gemm.blockwise_fp8_product(rows.codes, _to_steps(codes), group_sizes, rows.scales, scales,
                                      out_dtype=out_dtype, gather=table, first=first,
                                      whole=launched_whole(rows, planes, group_sizes, table))


def _fp8_bank_tangent(out_dtype: jnp.dtype, primals: tuple, tangents: tuple, value: jax.Array) -> jax.Array:
    del out_dtype
    from dew.nn.kernels.formats import Fp8Bank
    from dew.nn.kernels.xla_products import xla_ragged_dot

    x, _, planes, group_sizes, table, first = primals
    if first is not None:
        planes = tuple(jax.lax.dynamic_slice_in_dim(plane, first, group_sizes.shape[0]) for plane in planes)
    codes, scales = planes
    held = Fp8Bank(jax.lax.stop_gradient(codes), jax.lax.stop_gradient(scales))
    matrices = held.decoded(at_least_fp32(x.dtype))
    # Widened before they are read, so a token's routes add their cotangents wide and round once.
    moved = tangents[0].astype(matrices.dtype)
    return xla_ragged_dot(moved if table is None else moved[table], matrices, group_sizes,
                          preferred_element_type=matrices.dtype).astype(value.dtype)


_FP8_BANK_PRODUCT = contracted("test_an_fp8_banks_product_holds_every_order")(
    surrogate(_fp8_bank_value, _fp8_bank_tangent, nondiff_argnums=(6,)))


class RoundedRows:
    """Rows `x` `[tokens, depth]` rounded to `form`, in the form each product of them reads, each made once:
    their `values` in `compute` (`coded_rows`), or their `codes` where a bank holds an FP8 release's own
    (`fp8_row_codes`), of the values in `compute` where `x`, whose dtype its gradient takes, is wider."""

    def __init__(self, x: jax.Array, form: str, compute: Dtype):
        self.x, self.form, self.compute = x, form, compute

    @functools.cached_property
    def values(self) -> CodedRows:
        return coded_rows(self.x, self.form, self.compute)

    @functools.cached_property
    def codes(self) -> Fp8Rows:
        return fp8_row_codes(self.x.astype(self.compute), self.form)


def by_row(sums: jax.Array, scales: jax.Array) -> jax.Array:
    """A product's fp32 `sums`, each row times its input row's scale (`CodedRows.scales`)."""
    return sums * scales[:, None]
