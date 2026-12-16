"""Dew: an NVFP4 operand quantized in one launch (`launch`) at a supplied tensor scale (a delayed recipe's):
each 16 values' E4M3 scale and their E2M1 codes, two a byte, the blocks along the source's last axis or, for a
product that contracts the source's rows (a kernel gradient's tokens, a bank read transposed), along its rows
with the codes written transposed, by `bits.nvfp4_blocks`' own rule on each tile: under the run's fast forms
(the default) Transformer Engine's arithmetic, XLA's bytes, its codes a pair an instruction on Blackwell;
under the accurate forms the exact rule, its division `div.rn.f32`; its E4M3 candidate the CUDA convert's
either way. A tensor scale of the source's own is XLA's whole-tensor reduction
first, so its quantization stays XLA's (`formats.NvFp4Block.quantized`). Its selector (`QUANTIZE`) takes the
launch where the products it feeds run block-scaled (`mx_quantize.takes_launch`), else XLA's arithmetic."""


import jax
import jax.numpy as jnp

from dew.algebra import bits
from dew.nn.fake_quant import E4M3_MAX
from dew.nn.kernels import generation
from dew.nn.kernels.generation import Choice
from dew.nn.kernels.mx_quantize import QuantizeCase, interpreted, launched, supports, takes_launch
from dew.nn.kernels.selection import Kernel, Op
from dew.nn.kernels.templates.product import NVFP4

TILE, WARPS = (16, 256), 4
"""A program's tile of the source (rows, columns: whole 16-value blocks along either axis) and its warps: a
B200's quantize of 12288 rows of 2560 and of 9216, either orientation, ran fastest at 16 x 256 on every
shape, its 64 x 128 tile 1.3 to 1.7 times as long, four warps within 8% of eight either way."""

QUANTIZE: Op[QuantizeCase] = Op(
    Choice.NVFP4_QUANTIZE, (Kernel('pallas', supports(NVFP4.depth)), Kernel('xla', (), generic=True)),
    lambda case: 'pallas' if takes_launch(generation.device_generation()) else 'xla')
"""The NVFP4 quantization's selector: the launch where the products it feeds run block-scaled
(`mx_quantize.takes_launch`), as MXFP8's, or a call names it, else XLA's passes
(`formats.NvFp4Block.quantized`)."""


def quantized(x: jax.Array, tensor_scale: jax.Array | None, *, transpose: bool, live: jax.Array | None = None,
              tiled: bool = False) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """`x`'s NVFP4 codes (two a byte, uint8), E4M3 scales and tensor scale from the launch where its
    selector takes it, as `formats.NvFp4Block.packed` reads them (its `live`, the bound past which `x`'s
    rows read as zeros; its `tiled`, the scales in their block-scale tiles); None where XLA's arithmetic does
    (a tensor scale of `x`'s own among them). Its derivative is zero, a rounding's."""
    if tensor_scale is None or not launched(QUANTIZE, x, transpose=transpose):
        return None
    tensor = bits.nvfp4_given_scale(tensor_scale)
    codes, scales = launch(jax.lax.stop_gradient(x), tensor, transpose=transpose, interpret=interpreted(),
                           live=live, tiled=tiled)
    return codes, scales, tensor


def launch(x: jax.Array, tensor: jax.Array, *, transpose: bool, interpret: bool, tile: tuple[int, int] = TILE,
           warps: int = WARPS, over=None, live: jax.Array | None = None,
           tiled: bool = False) -> tuple[jax.Array, jax.Array]:
    """The launch over `x` (`[..., rows, depth]`) at the fp32 scalar `tensor`, `tile` and `warps`: codes two
    a byte (uint8, the even depth's in the low nibble) and E4M3 scales, `[..., depth / 2]` and
    `[..., depth / 16]`, or with `transpose` blocked along its rows, `[..., depth, rows / 2]` and
    `[..., depth, rows / 16]`; interpreted by Pallas where `interpret`. Under the run's fast forms
    (`bits.nvfp4_fast`) Transformer Engine's arithmetic (`bits.nvfp4_fast_scaled`), its codes rounded a pair
    an instruction where the GPU converts them (`_paired`); under the accurate forms `bits.nvfp4_blocks`'
    exact rule, `over` its per-element quotient (the run's, `bits.nvfp4_quotient`, where None, or a check's
    own). `live`, an int32 scalar: each matrix's rows (the last axis but one) from it on read as zeros, every
    row read where None. `tiled`, the scales stored in their block-scale tiles (`mosaic_sm100.scales_tiled`'s
    shape) as the products read them."""
    from dew.nn.kernels.templates import rows

    fast = bits.nvfp4_fast(jnp.float32)
    over = over or bits.nvfp4_quotient(jnp.float32)
    # A GPU whose tensor instructions read block-scaled operands (`takes_launch`, Blackwell's) converts FP4
    # a pair an instruction (PTX's `cvt.rn.satfinite.e2m1x2.f32`, sm_100a's and sm_120a's).
    converts = not interpret and takes_launch(generation.device_generation())

    def coded(values, scale):
        # The blocks along the laid rows' last axis: their scales and codes, two codes a byte, the even one in
        # the low nibble.
        across, along = values.shape
        blocks = values.reshape(across, along // NVFP4.depth, NVFP4.depth)
        if fast:
            # The encode scale divided out once a program, in its program (XLA's scalar division took four
            # launches of its own beside it on a B200), on a one-entry tensor: Triton's inline PTX takes no
            # scalar operand.
            encode = jnp.max(bits.nvfp4_encode_scale(jnp.full((1,), scale, jnp.float32)))
            scaled, scales = bits.nvfp4_fast_scaled(blocks, 2, encode, candidate=_e4m3)
            pairs = _paired(scaled.reshape(across, along), converts)
        else:
            codes, scales, _ = bits.nvfp4_blocks(blocks, 2, scale, encoded=True, over=over, candidate=_e4m3)
            pairs = _packed(codes.reshape(across, along))
        return pairs, jax.lax.bitcast_convert_type(scales, jnp.uint8)

    codes, scales = rows.map_blocks(x, coded, block=NVFP4.depth, name="nvfp4_quantize", transpose=transpose,
                                    interpret=interpret, code_dtype=jnp.uint8, pack=2, tensor=tensor,
                                    live=live, tile=tile, warps=warps, tiled=tiled)
    return codes, jax.lax.bitcast_convert_type(scales, NVFP4.scale)


def _paired(values: jax.Array, converts: bool) -> jax.Array:
    """fp32 `values` (`[rows, columns]`) as E2M1 codes two a byte (uint8, the even column's in the low
    nibble), rounded to nearest, ties to even, saturating finite: by PTX's `cvt.rn.satfinite.e2m1x2.f32` a
    pair where the launch `converts`, else by `bits.e2m1_codes`' integer rounding, the same codes. A pair's
    words are its columns' bits, read apart by an integer sum (a float one rounds a negative zero away)."""
    if not converts:
        return _packed(bits.e2m1_codes(values))
    from jax.experimental.pallas import triton as pltriton

    across, along = values.shape
    words = jax.lax.bitcast_convert_type(values, jnp.uint32).reshape(across, along // 2, 2)
    place = jax.lax.broadcasted_iota(jnp.uint32, words.shape, 2)
    even, odd = (jnp.sum(jnp.where(place == at, words, jnp.uint32(0)), axis=2) for at in (0, 1))
    # The pair's odd value in the byte's upper nibble, `cvt`'s first operand; the byte the word's low one, a
    # signless word (Triton's integers have no sign).
    [pairs] = pltriton.elementwise_inline_asm(
        "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b32 $0, {p, p, p, p}; }",
        args=[even, odd], constraints="=r,r,r", pack=1,
        result_shape_dtypes=[jax.ShapeDtypeStruct(even.shape, jnp.int32)])
    return pairs.astype(jnp.uint8)


def _packed(codes: jax.Array) -> jax.Array:
    """E2M1 `codes` (uint32 a code, `[rows, columns]`) two a byte, the even column's in the low nibble."""
    across, along = codes.shape
    shifts = jax.lax.broadcasted_iota(jnp.uint32, (across, along // 2, 2), 2) * jnp.uint32(4)
    return jnp.sum(codes.reshape(across, along // 2, 2) << shifts, axis=2).astype(jnp.uint8)


def _e4m3(ratio: jax.Array) -> jax.Array:
    """The E4M3FN code `fake_quant.fp8_codes`' CUDA arm gives: clipped to +-448, rounded to nearest even."""
    return jnp.clip(ratio, -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn)
