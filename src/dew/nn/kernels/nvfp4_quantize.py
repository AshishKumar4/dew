"""Dew: an NVFP4 operand quantized in one launch (`launch`) at a supplied tensor scale (a delayed recipe's):
each 16 values' E4M3 scale and their E2M1 codes, two a byte, the blocks along the source's last axis or, for a
product that contracts the source's rows (a kernel gradient's tokens, a bank read transposed), along its rows
with the codes written transposed, by `bits.nvfp4_blocks`' own rule on each tile, whose division is the run's
(`precision.divided`: the kernel's own fast fp32 division by default, `div.rn.f32` in the accurate forms) and
whose E4M3 candidate is the CUDA convert's. A tensor scale of the source's own is XLA's whole-tensor reduction
first, so its quantization stays XLA's (`formats.NvFp4Block.quantized`). Its selector (`QUANTIZE`) takes the
launch where a receipt measured it (`RECEIVED`, none yet) or a call names it, else XLA's arithmetic."""


import jax
import jax.numpy as jnp

from dew.algebra import bits
from dew.nn import precision
from dew.nn.fake_quant import E4M3_MAX
from dew.nn.kernels import generation
from dew.nn.kernels.generation import Choice
from dew.nn.kernels.mx_quantize import QuantizeCase, interpreted, launched, supports
from dew.nn.kernels.selection import Kernel, Op
from dew.nn.kernels.templates.product import NVFP4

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
    (`bits.nvfp4_blocks`' hook): the run's (`precision.divided`) where None, or a check's own. `live`, an
    int32 scalar: each matrix's rows (the last axis but one) from it on read as zeros, every row read where
    None."""
    from dew.nn.kernels.templates import rows

    over = over or precision.divided

    def coded(values, tensor):
        # The blocks along the laid rows' last axis: their scales and codes by `bits.nvfp4_blocks`' rule, the
        # codes paired into bytes, the even one in the low nibble.
        across, along = values.shape
        codes, scales, _ = bits.nvfp4_blocks(values.reshape(across, along // NVFP4.depth, NVFP4.depth), 2,
                                             tensor, encoded=True, over=over, candidate=_e4m3)
        shifts = jax.lax.broadcasted_iota(jnp.uint32, (across, along // 2, 2), 2) * jnp.uint32(4)
        pairs = jnp.sum(codes.reshape(across, along // 2, 2) << shifts, axis=2).astype(jnp.uint8)
        return pairs, jax.lax.bitcast_convert_type(scales, jnp.uint8)

    codes, scales = rows.map_blocks(x, coded, block=NVFP4.depth, name="nvfp4_quantize", transpose=transpose,
                                    interpret=interpret, code_dtype=jnp.uint8, pack=2, tensor=tensor,
                                    live=live, tile=tile, warps=warps)
    return codes, jax.lax.bitcast_convert_type(scales, NVFP4.scale)


def _e4m3(ratio: jax.Array) -> jax.Array:
    """The E4M3FN code `fake_quant.fp8_codes`' CUDA arm gives: clipped to +-448, rounded to nearest even."""
    return jnp.clip(ratio, -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn)
