"""Dew: an NVFP4 operand quantized in one launch (`launch`) at a supplied or computed tensor scale:
each 16 values' E4M3 scale and their E2M1 codes, two a byte, the blocks along the source's last axis or, for a
product that contracts the source's rows (a kernel gradient's tokens, a bank read transposed), along its rows
with the codes written transposed, by `bits.nvfp4_blocks`' own rule on each tile: under the run's fast forms
(the default) Transformer Engine's arithmetic, XLA's bytes, its codes a pair an instruction on Blackwell;
under the accurate forms the exact rule, its division `div.rn.f32`; its E4M3 candidate the CUDA convert's
either way. A tensor scale of the source's own is XLA's whole-tensor reduction
first. Its selector (`QUANTIZE`) takes the
launch where the products it feeds run block-scaled (`mx_quantize.takes_launch`), else XLA's arithmetic."""


import functools

import jax
import jax.numpy as jnp

from dew.nn.kernels import bits, generation
from dew.nn.kernels.generation import Choice
from dew.nn.kernels.mx_quantize import QuantizeCase, e4m3, launched, rime_quantized, supports, takes_launch
from dew.nn.kernels.selection import Kernel, Op
from dew.nn.kernels.templates.product import NVFP4

QUANTIZE: Op[QuantizeCase] = Op(
    Choice.NVFP4_QUANTIZE,
    (Kernel('rime', supports("nvfp4"), rime=True), Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if takes_launch(generation.device_generation()) else 'xla')
"""The NVFP4 quantization's selector: Rime's launch where the products it feeds run block-scaled
(`mx_quantize.takes_launch`), as MXFP8's, or a call names it, else XLA's passes
(`formats.NvFp4Block.quantized`)."""


def quantized(x: jax.Array, tensor_scale: jax.Array | None, *, transpose: bool, live: jax.Array | None = None,
              tiled: bool = False, slices: tuple[int, ...] = ()
              ) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """`x`'s NVFP4 codes (two a byte, uint8), E4M3 scales and tensor scale from the launch where its
    selector takes it, as `formats.NvFp4Block.packed` reads them (its `live`, the bound past which `x`'s
    rows read as zeros; its `tiled`, the scales in their block-scale tiles). Only the returned tensor
    scale carries a derivative. The launch takes the rounded operands as constants."""
    from dew.nn.kernels.formats import live_rows

    if not launched(QUANTIZE, x, transpose=transpose):
        return None
    tensor = (bits.nvfp4_own_scale(live_rows(x, live).astype(jnp.float32)) if tensor_scale is None
              else bits.nvfp4_given_scale(tensor_scale))
    codes, scales = launch(jax.lax.stop_gradient(x), jax.lax.stop_gradient(tensor), transpose=transpose,
                           live=live, tiled=tiled, slices=slices)
    return codes, scales, tensor


def launch(x: jax.Array, tensor: jax.Array, *, transpose: bool, live: jax.Array | None = None,
           tiled: bool = False, slices: tuple[int, ...] = ()) -> tuple[jax.Array, jax.Array]:
    """Rime's launch over `x` (`[..., rows, depth]`, `rime.block_quantize`) at the fp32 scalar `tensor`:
    codes two a byte (uint8, the even depth's in the low nibble) and E4M3 scales, `[..., depth / 2]` and
    `[..., depth / 16]`, or with `transpose` blocked along its rows, `[..., depth, rows / 2]` and
    `[..., depth, rows / 16]`, by `coded`'s rule. `live`, an int32 scalar: each matrix's rows (the last axis
    but one) from it on read as zeros, every row read where None. `tiled`, the scales stored in their
    block-scale tiles (`mosaic_sm100.scales_tiled`'s shape) as the products read them. With `slices`, each
    block's residual terms (`bits.nvfp4_slices`), a launch a term coding what the terms before it left, the
    codes and scales of each requested term beside one another in each block (`_interleaved`, as
    `formats.NvFp4Block.quantized` lays them; one launch reading the source once for every term is Rime's to
    come); their scales land at the same indices as the codes."""
    from dew.nn.kernels.templates import mosaic_sm100

    accurate = generation.numerics().forms == "accurate"

    def encode(values, scale, *, tiled: bool = False):
        codes, scales = rime_quantized(values, format="nvfp4", transpose=transpose, tiled_scales=tiled,
                                       live=live, tensor_scale_buf=scale, accurate=accurate)
        return codes, scales, scale

    if not slices:
        codes, scales, _ = encode(x, tensor, tiled=tiled)
        return codes, jax.lax.bitcast_convert_type(scales, NVFP4.scale)
    terms, _ = bits.nvfp4_slices(x.astype(jnp.float32), tensor, slices, encode=encode,
                                 restore=functools.partial(_restored, transpose=transpose))
    codes, scales = (_interleaved(each, per)
                     for each, per in zip(zip(*terms, strict=True), (NVFP4.depth // 2, 1), strict=True))
    scales = jax.lax.bitcast_convert_type(scales, NVFP4.scale)
    return codes, mosaic_sm100.scales_tiled(scales) if tiled else scales


def _interleaved(terms: tuple[jax.Array, ...], per: int) -> jax.Array:
    """Each block's `per` bytes of every term beside one another along the blocks' last axis."""
    *lead, along = terms[0].shape
    return jnp.stack([each.reshape(*lead, along // per, per) for each in terms], axis=-2).reshape(*lead, -1)


def _restored(codes: jax.Array, scales: jax.Array, *, transpose: bool) -> jax.Array:
    """The values a term's `codes` and scale bytes stand for (each code times its block's E4M3 scale), in
    the source's layout: what the next term codes the rest of (`bits.nvfp4_slices`' `restore`)."""
    shifts = jax.lax.broadcasted_iota(jnp.uint32, (*codes.shape, 2), codes.ndim) * jnp.uint32(4)
    nibbles = (codes.astype(jnp.uint32)[..., None] >> shifts) & jnp.uint32(15)
    blocks = bits.decoded(nibbles.reshape(*codes.shape[:-1], -1, NVFP4.depth), bits.E2M1)
    values = (blocks * bits.scales_decoded(scales)[..., None]).reshape(*codes.shape[:-1], -1)
    return jnp.swapaxes(values, -2, -1) if transpose else values


def coded(values: jax.Array, tensor: jax.Array, *, fast: bool) -> tuple[jax.Array, jax.Array]:
    """fp32 `values`' NVFP4 codes two a byte (uint8, the even column's in the low nibble) and E4M3 scale
    bytes (uint8), each 16 along their last axis at the fp32 `tensor` scale: Transformer Engine's
    arithmetic where `fast` (`bits.nvfp4_fast_scaled`, the run's fast forms), else `bits.nvfp4_blocks`'
    least E4M3 scale and exact quotient (`div.rn.f32`); `rime.block_quantize`'s meaning."""
    blocks = values.reshape(*values.shape[:-1], -1, NVFP4.depth)
    axis = blocks.ndim - 1
    if fast:
        scaled, scales = bits.nvfp4_fast_scaled(blocks, axis, bits.nvfp4_encode_scale(tensor), candidate=e4m3)
        codes = bits.e2m1_codes(scaled.reshape(values.shape))
    else:
        raw, scales, _ = bits.nvfp4_blocks(blocks, axis, tensor, encoded=True,
                                           over=bits.nvfp4_quotient(jnp.float32), candidate=e4m3)
        codes = raw.reshape(values.shape)
    return packed(codes), jax.lax.bitcast_convert_type(scales, jnp.uint8)


def packed(codes: jax.Array) -> jax.Array:
    """E2M1 `codes` (uint32 a code, `[..., depth]`) two a byte, the even column's in the low nibble."""
    shape = (*codes.shape[:-1], codes.shape[-1] // 2, 2)
    shifts = jax.lax.broadcasted_iota(jnp.uint32, shape, len(shape) - 1) * jnp.uint32(4)
    return jnp.sum(codes.reshape(shape) << shifts, axis=-1).astype(jnp.uint8)
