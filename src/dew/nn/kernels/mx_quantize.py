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
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from dew.nn.float_bits import exact_power2
from dew.nn.kernels import generation, launches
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

E4M3_LARGEST = float(jnp.finfo(jnp.float8_e4m3fn).max)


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


def _blocks_fit(case: QuantizeCase) -> bool:
    """Whether the blocks' axis holds whole blocks and neither axis is empty."""
    along = case.rows if case.transpose else case.depth
    return case.rows > 0 and case.depth > 0 and along % MXFP8.depth == 0


SUPPORTS: tuple[Requirement[QuantizeCase], ...] = (
    Requirement('capability', lambda case: generation.cuda_at_least(8, 9),
                "the E4M3 convert needs a GPU of sm89 or later", row=INHERENT),
    Requirement('dtype', lambda case: case.dtype in DTYPES,
                lambda case: f"the launch reads bf16, fp16 or fp32 sources, not {case.dtype}", row=INHERENT),
    Requirement('blocks', _blocks_fit, "the source holds no whole 32-value blocks along its blocks' axis",
                row=INHERENT),
    Requirement('placement', lambda case: case.whole,
                "a mesh axis splits the source, which the launch reads whole", row='ledger 1306'),
)
"""What the launch needs of a quantization: a GPU with E4M3 converts, a 16- or 32-bit float source, whole
blocks along its blocks' axis, and the source whole."""

QUANTIZE: Op[QuantizeCase] = Op(
    Choice.MX_QUANTIZE, (Kernel('pallas', SUPPORTS), Kernel('xla', (), generic=True)),
    lambda case: 'pallas' if generation.device_generation() in RECEIVED else 'xla')
"""The MXFP8 quantization's selector: the launch where a receipt measured it (`RECEIVED`) or a call names
it, else XLA's passes (`formats.MxFp8.quantized`)."""


def quantized(x: jax.Array, *, transpose: bool) -> tuple[jax.Array, jax.Array] | None:
    """`x`'s MXFP8 codes and E8M0 scales from the launch where its selector takes it, as
    `formats.MxFp8.quantized` lays them; None where XLA's arithmetic does. Its derivative is zero, a
    rounding's: the launch reads `x` past a gradient stop."""
    rows = x.shape[-2] if transpose and x.ndim >= 2 else math.prod(x.shape[:-1])
    case = QuantizeCase(jnp.dtype(x.dtype), rows, x.shape[-1] if x.ndim else 0, transpose,
                        launched_whole(x))
    if (transpose and x.ndim < 2) or select(QUANTIZE, case).kernel != 'pallas':
        return None
    # Interpreted where the call is placed off a GPU (a CPU's check of an assumed B300 runs it there).
    interpret = generation.placed_platform() != 'gpu'
    return launch(jax.lax.stop_gradient(x), transpose=transpose, interpret=interpret)


def launch(x: jax.Array, *, transpose: bool, interpret: bool, tile: tuple[int, int] = TILE,
           warps: int = WARPS) -> tuple[jax.Array, jax.Array]:
    """The launch over `x` (`[..., rows, depth]`) at `tile` and `warps`: codes float8_e4m3fn and scales
    float8_e8m0fnu, `x`'s shape and `[..., depth / 32]`, or with `transpose` blocked along its rows,
    `[..., depth, rows]` and `[..., depth, rows / 32]`; interpreted by Pallas where `interpret`."""
    depth = x.shape[-1]
    if transpose:
        groups, rows = math.prod(x.shape[:-2]), x.shape[-2]
        codes_shape, scales_shape = (groups * depth, rows), (groups * depth, rows // MXFP8.depth)
        laid = (*x.shape[:-2], depth, rows)
    else:
        groups, rows = 1, math.prod(x.shape[:-1])
        codes_shape, scales_shape = (rows, depth), (rows, depth // MXFP8.depth)
        laid = x.shape
    source = x.reshape(groups * rows, depth)
    codes, scales = launches.pallas_call(
        lambda x_ref, codes_ref, scales_ref: _quantize(x_ref, codes_ref, scales_ref, transpose=transpose,
                                                       rows=rows, tile=tile),
        out_shape=(jax.ShapeDtypeStruct(codes_shape, jnp.float8_e4m3fn),
                   jax.ShapeDtypeStruct(scales_shape, jnp.uint8)),
        grid=(pl.cdiv(groups * rows, tile[0]), pl.cdiv(depth, tile[1])),
        compiler_params=plgpu.CompilerParams(num_warps=warps, num_stages=1), interpret=interpret,
        name="mx_quantize")(source)
    stored = jax.lax.bitcast_convert_type(scales, MXFP8.scale)
    return codes.reshape(laid), stored.reshape(*laid[:-1], laid[-1] // MXFP8.depth)


def _quantize(x_ref, codes_ref, scales_ref, *, transpose: bool, rows: int, tile: tuple[int, int]):
    """One program's tile: its blocks' scales and codes, stored where `launch` lays them (a transposed
    source's row `n` of group `n // rows` at column `n % rows` of that group's rows of `depth`)."""
    total, depth = x_ref.shape
    n = pl.program_id(0) * tile[0] + jnp.arange(tile[0])
    c = pl.program_id(1) * tile[1] + jnp.arange(tile[1])
    held = (n[:, None] < total) & (c[None, :] < depth)
    x = plgpu.load(x_ref.at[n[:, None], c[None, :]], mask=held, other=0).astype(jnp.float32)
    codes, scales = _coded(x, along=0 if transpose else 1)
    if not transpose:
        b = pl.program_id(1) * (tile[1] // MXFP8.depth) + jnp.arange(tile[1] // MXFP8.depth)
        plgpu.store(codes_ref.at[n[:, None], c[None, :]], codes, mask=held)
        plgpu.store(scales_ref.at[n[:, None], b[None, :]], scales,
                    mask=(n[:, None] < total) & (b[None, :] < depth // MXFP8.depth))
        return
    # Each source row's group and its place there; the codes' rows are each group's depth.
    out = (n // rows)[None, :] * depth + c[:, None]
    plgpu.store(codes_ref.at[out, (n % rows)[None, :]], codes.T, mask=held.T)
    starts = pl.program_id(0) * tile[0] + jnp.arange(tile[0] // MXFP8.depth) * MXFP8.depth
    blocks = (starts // rows)[None, :] * depth + c[:, None]
    plgpu.store(scales_ref.at[blocks, (starts % rows // MXFP8.depth)[None, :]], scales.T,
                mask=(c[:, None] < depth) & (starts[None, :] < total))


def _coded(x: jax.Array, *, along: int) -> tuple[jax.Array, jax.Array]:
    """A float32 tile's E4M3 codes and E8M0 scale bytes (uint8), its blocks of 32 along axis `along`: each
    block's scale `formats.mxfp8_scale_bytes`' of its largest magnitude, read off its words (a NaN's above
    an infinity's above every finite one's, as `float_bits.largest_magnitude` orders them), the values times
    the scale's exact reciprocal power, then rounded to E4M3, past 448 saturated and a NaN kept."""
    rows, columns = x.shape
    per = MXFP8.depth
    blocks = x.reshape(rows // per, per, columns) if along == 0 else x.reshape(rows, columns // per, per)
    reduced = 1 if along == 0 else 2
    words = jax.lax.bitcast_convert_type(blocks, jnp.uint32) & np.uint32(0x7FFFFFFF)
    peak = jax.lax.bitcast_convert_type(jnp.max(words, axis=reduced, keepdims=True), jnp.float32)
    exponent, stored = mxfp8_scale_bytes(peak)
    power = exact_power2(-exponent, jnp.float32)
    scaled = blocks * power
    # Past E4M3's largest a value saturates there, as the CUDA convert's satfinite does; a NaN stays one.
    saturated = jnp.where(scaled > 0, E4M3_LARGEST, -E4M3_LARGEST)
    scaled = jnp.where(jnp.abs(scaled) > E4M3_LARGEST, saturated, scaled)
    codes = scaled.astype(jnp.float8_e4m3fn).reshape(rows, columns)
    scales = stored.astype(jnp.uint8).squeeze(reduced)
    return codes, scales
