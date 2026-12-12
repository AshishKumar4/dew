"""Dew: an NVFP4 operand quantized in one launch (`launch`) at a supplied tensor scale (a delayed recipe's):
each 16 values' E4M3 scale and their E2M1 codes, two a byte, the blocks along the source's last axis or, for a
product that contracts the source's rows (a kernel gradient's tokens, a bank read transposed), along its rows
with the codes written transposed, by `bits.nvfp4_blocks`' own rule on each tile, whose division is the
kernel's own fast fp32 division in the run's fast forms and `precision.correctly_rounded_divide`'s (PTX's
`div.rn.f32`) in its accurate ones (`Numerics.forms`: fast by default, accurate one option away), and whose
E4M3 candidate is the CUDA convert's. A tensor scale of the source's own is XLA's whole-tensor reduction
first, so its quantization stays XLA's (`formats.NvFp4Block.quantized`). Its selector (`QUANTIZE`) takes the
launch where a receipt measured it (`RECEIVED`, none yet) or a call names it, else XLA's arithmetic."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from dew.algebra import bits
from dew.nn.fake_quant import E4M3_MAX
from dew.nn.kernels import generation, launches
from dew.nn.kernels.generation import Choice
from dew.nn.kernels.mx_quantize import QuantizeCase, interpreted, launched, supports
from dew.nn.kernels.selection import Kernel, Op
from dew.nn.kernels.templates.product import NVFP4
from dew.nn.precision import correctly_rounded_divide

TILE, WARPS = (64, 128), 4
"""A program's tile of the source (rows, columns: whole 16-value blocks along either axis) and its warps."""

RECEIVED: frozenset[str] = frozenset()
"""The generations a receipt measured the launch faster than XLA's passes or at parity, its bytes theirs:
none yet, so XLA's stays the default and the launch runs where a call names it."""

QUANTIZE: Op[QuantizeCase] = Op(
    Choice.NVFP4_QUANTIZE, (Kernel('pallas', supports(NVFP4.depth)), Kernel('xla', (), generic=True)),
    lambda case: 'pallas' if generation.device_generation() in RECEIVED else 'xla')
"""The NVFP4 quantization's selector: the launch where a receipt measured it (`RECEIVED`) or a call names
it, else XLA's passes (`formats.NvFp4Block.quantized`)."""


def quantized(x: jax.Array, tensor_scale: jax.Array | None, *, transpose: bool, live: jax.Array | None = None
              ) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """`x`'s NVFP4 codes (two a byte, uint8), E4M3 scales and tensor scale from the launch where its
    selector takes it, as `formats.NvFp4Block.packed` reads them (its `live`, the bound past which `x`'s
    rows read as zeros); None where XLA's arithmetic does (a tensor scale of `x`'s own among them). Its
    derivative is zero, a rounding's."""
    if tensor_scale is None or not launched(QUANTIZE, x, transpose=transpose):
        return None
    tensor = bits.nvfp4_given_scale(tensor_scale)
    codes, scales = launch(jax.lax.stop_gradient(x), tensor, transpose=transpose, interpret=interpreted(),
                           live=live)
    return codes, scales, tensor


def launch(x: jax.Array, tensor: jax.Array, *, transpose: bool, interpret: bool, tile: tuple[int, int] = TILE,
           warps: int = WARPS, over=None, live: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """The launch over `x` (`[..., rows, depth]`) at the fp32 scalar `tensor`, `tile` and `warps`: codes two
    a byte (uint8, the even depth's in the low nibble) and E4M3 scales, `[..., depth / 2]` and
    `[..., depth / 16]`, or with `transpose` blocked along its rows, `[..., depth, rows / 2]` and
    `[..., depth, rows / 16]`; interpreted by Pallas where `interpret`. `over`, the per-element quotient
    (`bits.nvfp4_blocks`' hook): `quotient`'s where None, or a check's own. `live`, an int32 scalar: each
    matrix's rows (the last axis but one) from it on read as zeros, every row read where None."""
    depth = x.shape[-1]
    if transpose:
        groups, rows = math.prod(x.shape[:-2]), x.shape[-2]
        codes_shape, scales_shape = (groups * depth, rows // 2), (groups * depth, rows // NVFP4.depth)
        laid = (*x.shape[:-2], depth, rows)
    else:
        groups, rows = 1, math.prod(x.shape[:-1])
        codes_shape, scales_shape = (rows, depth // 2), (rows, depth // NVFP4.depth)
        laid = x.shape
    period = x.shape[-2] if x.ndim >= 2 else 1
    bound = jnp.reshape(jnp.asarray(period if live is None else live, jnp.int32), (1,))
    codes, scales = launches.pallas_call(
        lambda x_ref, tensor_ref, live_ref, codes_ref, scales_ref: _quantize(
            x_ref, tensor_ref, live_ref, codes_ref, scales_ref, transpose=transpose, rows=rows, period=period,
            tile=tile, over=over or quotient()),
        out_shape=(jax.ShapeDtypeStruct(codes_shape, jnp.uint8),
                   jax.ShapeDtypeStruct(scales_shape, jnp.uint8)),
        grid=(pl.cdiv(groups * rows, tile[0]), pl.cdiv(depth, tile[1])),
        compiler_params=plgpu.CompilerParams(num_warps=warps, num_stages=1), interpret=interpret,
        name="nvfp4_quantize")(x.reshape(groups * rows, depth), jnp.reshape(tensor, (1,)).astype(jnp.float32),
                               bound)
    stored = jax.lax.bitcast_convert_type(scales, NVFP4.scale)
    return (codes.reshape(*laid[:-1], laid[-1] // 2),
            stored.reshape(*laid[:-1], laid[-1] // NVFP4.depth))


def quotient():
    """The launch's per-element quotient in the run's forms (`Numerics.forms`): the kernel's own fast fp32
    division in the fast forms, IEEE division's rounded to nearest (`precision.correctly_rounded_divide`,
    `div.rn.f32` in a Triton kernel) in the accurate ones."""
    if generation.numerics().forms == "accurate":
        return correctly_rounded_divide
    return lambda blocks, tensor: blocks / tensor


def _e4m3(ratio: jax.Array) -> jax.Array:
    """The E4M3FN code `fake_quant.fp8_codes`' CUDA arm gives: clipped to +-448, rounded to nearest even."""
    return jnp.clip(ratio, -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn)


def _quantize(x_ref, tensor_ref, live_ref, codes_ref, scales_ref, *, transpose: bool, rows: int, period: int,
              tile: tuple[int, int], over):
    """One program's tile: its blocks' scales and codes by `bits.nvfp4_blocks`' rule, the codes paired into
    bytes, stored where `launch` lays them (a transposed source's row `n` of group `n // rows` at column
    `n % rows` of that group's rows of `depth`), each matrix's rows (`period` of them) past `live_ref`'s
    bound read as zeros."""
    total, depth = x_ref.shape
    n = pl.program_id(0) * tile[0] + jnp.arange(tile[0])
    c = pl.program_id(1) * tile[1] + jnp.arange(tile[1])
    held = (n[:, None] < total) & (c[None, :] < depth)
    live = held & ((n % period) < live_ref[0])[:, None]
    x = plgpu.load(x_ref.at[n[:, None], c[None, :]], mask=live, other=0).astype(jnp.float32)
    # The blocks along the laid rows' last axis: the source's columns, or its rows transposed.
    laid = x.T if transpose else x
    across, along = laid.shape
    codes, scales, _ = bits.nvfp4_blocks(laid.reshape(across, along // NVFP4.depth, NVFP4.depth), 2,
                                         tensor_ref[0], encoded=True, over=over, candidate=_e4m3)
    shifts = jax.lax.broadcasted_iota(jnp.uint32, (across, along // 2, 2), 2) * jnp.uint32(4)
    pairs = jnp.sum(codes.reshape(across, along // 2, 2) << shifts, axis=2).astype(jnp.uint8)
    stored = jax.lax.bitcast_convert_type(scales, jnp.uint8)
    if not transpose:
        p = pl.program_id(1) * (tile[1] // 2) + jnp.arange(tile[1] // 2)
        b = pl.program_id(1) * (tile[1] // NVFP4.depth) + jnp.arange(tile[1] // NVFP4.depth)
        plgpu.store(codes_ref.at[n[:, None], p[None, :]], pairs,
                    mask=(n[:, None] < total) & (p[None, :] < depth // 2))
        plgpu.store(scales_ref.at[n[:, None], b[None, :]], stored,
                    mask=(n[:, None] < total) & (b[None, :] < depth // NVFP4.depth))
        return
    # Each source row's group and its place there; the codes' rows are each group's depth.
    starts = pl.program_id(0) * tile[0] + jnp.arange(tile[0] // 2) * 2
    out = (starts // rows)[None, :] * depth + c[:, None]
    plgpu.store(codes_ref.at[out, (starts % rows // 2)[None, :]], pairs,
                mask=(c[:, None] < depth) & (starts[None, :] < total))
    starts = pl.program_id(0) * tile[0] + jnp.arange(tile[0] // NVFP4.depth) * NVFP4.depth
    blocks = (starts // rows)[None, :] * depth + c[:, None]
    plgpu.store(scales_ref.at[blocks, (starts % rows // NVFP4.depth)[None, :]], stored,
                mask=(c[:, None] < depth) & (starts[None, :] < total))
