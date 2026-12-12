"""Dew: an MXFP8 operand quantized in one launch (`launch`): each 32 values' E8M0 scale from their largest
magnitude's exponent and their E4M3 codes, the blocks along the source's last axis or, for a product that
contracts the source's rows (a kernel gradient's tokens, a bank read transposed), along its rows with the
codes written transposed, as `formats.MxFp8.quantized` states the rule, whose XLA arithmetic takes a pass
for the block maximum, another for the scale's select and another for the codes' convert. Its selector
(`QUANTIZE`) takes the launch where a receipt measured it faster (`RECEIVED`), else XLA's arithmetic."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.fake_quant import E4M3_MAX
from dew.nn.float_bits import exact_power2, largest_magnitude
from dew.nn.kernels import formats, generation
from dew.nn.kernels.formats import mxfp8_scale_bytes
from dew.nn.kernels.generation import INHERENT, Choice
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.kernels.templates.gemm import launched_whole
from dew.nn.kernels.templates.product import MXFP8

TILE, WARPS = (64, 128), 4
"""A program's tile of the source (rows, columns: whole 32-value blocks along either axis) and its warps."""

DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32))
"""The sources the launch reads, each exact in float32, its arithmetic's width."""

RECEIVED = frozenset({'sm103'})
"""The generations a receipt measured the launch faster than XLA's passes or at parity, its bytes theirs: a
B300's. Elsewhere XLA's stays the default and the launch runs where a call names it."""

@dataclasses.dataclass(frozen=True)
class QuantizeCase:
    """A quantization as its selector reads it (`QUANTIZE`): the source's `dtype`, its rows (its leading
    axes together; with `transpose`, its last but one axis, each group's) and `depth` (its last axis),
    whether the blocks run along its rows (`transpose`), and whether a launch reads it whole (`whole`)."""

    dtype: np.dtype
    rows: int
    depth: int
    transpose: bool
    whole: bool


def supports(block: int) -> tuple[Requirement[QuantizeCase], ...]:
    """What a quantization launch of `block`-value blocks needs (this one's, `nvfp4_quantize`'s): a GPU with
    E4M3 converts, a 16- or 32-bit float source, whole blocks along its blocks' axis (neither axis empty),
    and the source whole."""
    def fit(case: QuantizeCase) -> bool:
        along = case.rows if case.transpose else case.depth
        return case.rows > 0 and case.depth > 0 and along % block == 0

    return (
        Requirement('capability', lambda case: generation.cuda_at_least(8, 9),
                    "the E4M3 convert needs a GPU of sm89 or later", row=INHERENT),
        Requirement('dtype', lambda case: case.dtype in DTYPES,
                    lambda case: f"the launch reads bf16, fp16 or fp32 sources, not {case.dtype}",
                    row=INHERENT),
        Requirement('blocks', fit, f"the source holds no whole {block}-value blocks along its blocks' axis",
                    row=INHERENT),
        Requirement('placement', lambda case: case.whole,
                    "a mesh axis splits the source, which the launch reads whole", row='ledger 1306'),
    )


SUPPORTS = supports(MXFP8.depth)
"""What the MXFP8 launch needs of a quantization (`supports`)."""

QUANTIZE: Op[QuantizeCase] = Op(
    Choice.MX_QUANTIZE, (Kernel('pallas', SUPPORTS), Kernel('xla', (), generic=True)),
    lambda case: 'pallas' if generation.device_generation() in RECEIVED else 'xla')
"""The MXFP8 quantization's selector: the launch where a receipt measured it (`RECEIVED`) or a call names
it, else XLA's passes (`formats.MxFp8.quantized`)."""


def quantized(x: jax.Array, *, transpose: bool, live: jax.Array | None = None
              ) -> tuple[jax.Array, jax.Array] | None:
    """`x`'s MXFP8 codes and E8M0 scales from the launch where its selector takes it, as
    `formats.MxFp8.quantized` lays them (its `live`, the bound past which `x`'s rows read as zeros); None
    where XLA's arithmetic does. Its derivative is zero, a rounding's: the launch reads `x` past a gradient
    stop."""
    if not launched(QUANTIZE, x, transpose=transpose):
        return None
    return launch(jax.lax.stop_gradient(x), transpose=transpose, interpret=interpreted(), live=live)


def launched(op: Op[QuantizeCase], x: jax.Array, *, transpose: bool) -> bool:
    """Whether `op` (`QUANTIZE`, `nvfp4_quantize.QUANTIZE`) runs its launch on `x` (blocked along its rows
    with `transpose`, each group's), as its selector decides (`QuantizeCase`)."""
    if transpose and x.ndim < 2:
        return False
    rows = x.shape[-2] if transpose else math.prod(x.shape[:-1])
    case = QuantizeCase(jnp.dtype(x.dtype), rows, x.shape[-1] if x.ndim else 0, transpose, launched_whole(x))
    return select(op, case).kernel == 'pallas'


def interpreted() -> bool:
    """Whether a quantization launch interprets: where its call is placed off a GPU (a CPU's check of an
    assumed GPU runs it there)."""
    return generation.placed_platform() != 'gpu'


def launch(x: jax.Array, *, transpose: bool, interpret: bool, tile: tuple[int, int] = TILE,
           warps: int = WARPS, live: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """The launch over `x` (`[..., rows, depth]`) at `tile` and `warps`: codes float8_e4m3fn and scales
    float8_e8m0fnu, `x`'s shape and `[..., depth / 32]`, or with `transpose` blocked along its rows,
    `[..., depth, rows]` and `[..., depth, rows / 32]`; interpreted by Pallas where `interpret`. `live`, an
    int32 scalar: each group's rows from it on read as zeros, every row read where None."""
    codes, scales = _run(x, transpose, interpret, tile, warps, live, None)
    return codes, jax.lax.bitcast_convert_type(scales, MXFP8.scale)


def decoded_launch(x: jax.Array, *, transpose: bool, interpret: bool, dtype, tile: tuple[int, int] = TILE,
                   warps: int = WARPS) -> jax.Array:
    """`launch`'s quantization of `x`, its values stored in `x`'s layout in `dtype` (`MxFp8.decoded`'s
    arithmetic, each code times its block's scale) in place of its codes and scales."""
    return _run(x, transpose, interpret, tile, warps, None, jnp.dtype(dtype))


def _run(x: jax.Array, transpose: bool, interpret: bool, tile: tuple[int, int], warps: int, live, decoded):
    """The launch over `x` (`rows.map_blocks`, its blocks of 32 along the source's columns or, transposed, its
    rows; each matrix's rows past `live` read as zeros): its codes and scale bytes as `launch` lays them, or
    its values in `decoded` in `x`'s own layout where given."""
    from dew.nn.kernels.templates import rows

    def coded(values):
        return _coded(values, along=1)

    def values_of(values):
        return _decoded(values, along=1, dtype=decoded)

    return rows.map_blocks(x, coded if decoded is None else values_of, block=MXFP8.depth,
                           name="mx_quantize" if decoded is None else "mx_dequantize", transpose=transpose,
                           interpret=interpret, code_dtype=jnp.float8_e4m3fn if decoded is None else decoded,
                           live=live, decoded=decoded is not None, tile=tile, warps=warps)


def _coded(x: jax.Array, *, along: int) -> tuple[jax.Array, jax.Array]:
    """A float32 tile's E4M3 codes and E8M0 scale bytes (uint8), its blocks of 32 along axis `along`
    (`_blocked`)."""
    codes, stored, reduced = _blocked(x, along)
    return codes.reshape(x.shape), stored.astype(jnp.uint8).squeeze(reduced)


def _decoded(x: jax.Array, *, along: int, dtype) -> jax.Array:
    """A float32 tile's values quantized (`_blocked`) and decoded in `dtype` (`formats.MxFp8.decoded`'s
    arithmetic): each code times its block's scale."""
    codes, stored, _ = _blocked(x, along)
    held = stored.astype(jnp.int32)
    exponent, invalid = (jnp.broadcast_to(each, codes.shape) for each in (held - 127, held == 0xFF))
    return formats._mxfp8_decoded(dtype, codes, exponent, invalid).reshape(x.shape)


def _blocked(x: jax.Array, along: int) -> tuple[jax.Array, jax.Array, int]:
    """A float32 tile's blocks of 32 along axis `along`: their E4M3 codes in the blocks' shape, each block's
    scale `formats.mxfp8_scale_bytes`' of its largest magnitude (`float_bits.largest_magnitude`'s) kept
    along the reduced axis, and that axis; the values times the scale's exact reciprocal power, then rounded
    to E4M3, past 448 saturated and a NaN kept."""
    rows, columns = x.shape
    per = MXFP8.depth
    blocks = x.reshape(rows // per, per, columns) if along == 0 else x.reshape(rows, columns // per, per)
    reduced = 1 if along == 0 else 2
    exponent, stored = mxfp8_scale_bytes(largest_magnitude(blocks, reduced, keepdims=True))
    power = exact_power2(-exponent, jnp.float32)
    scaled = blocks * power
    # Past E4M3's largest a value saturates there, as the CUDA convert's satfinite does; a NaN stays one.
    saturated = jnp.where(scaled > 0, E4M3_MAX, -E4M3_MAX)
    scaled = jnp.where(jnp.abs(scaled) > E4M3_MAX, saturated, scaled)
    return scaled.astype(jnp.float8_e4m3fn), stored, reduced
