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

from dew.nn.fake_quant import E4M3_MAX
from dew.nn.float_bits import exact_power2, largest_magnitude
from dew.nn.kernels import formats, generation, launches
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
    stored = jax.lax.bitcast_convert_type(scales, MXFP8.scale)
    laid = (*x.shape[:-2], x.shape[-1], x.shape[-2]) if transpose else x.shape
    return codes.reshape(laid), stored.reshape(*laid[:-1], laid[-1] // MXFP8.depth)


def decoded_launch(x: jax.Array, *, transpose: bool, interpret: bool, dtype, tile: tuple[int, int] = TILE,
                   warps: int = WARPS) -> jax.Array:
    """`launch`'s quantization of `x`, its values stored in `x`'s layout in `dtype` (`MxFp8.decoded`'s
    arithmetic, each code times its block's scale) in place of its codes and scales."""
    (values,) = _run(x, transpose, interpret, tile, warps, None, jnp.dtype(dtype))
    return values.reshape(x.shape)


def _run(x: jax.Array, transpose: bool, interpret: bool, tile: tuple[int, int], warps: int, live, decoded):
    """The launch over `x`: its codes and scale bytes as `launch` lays them, or its values in `decoded` in
    `x`'s own layout where given."""
    depth = x.shape[-1]
    groups, rows = (math.prod(x.shape[:-2]), x.shape[-2]) if transpose else (1, math.prod(x.shape[:-1]))
    # The live bound counts each matrix's rows (the last axis but one), whichever way its blocks lie.
    period = x.shape[-2] if x.ndim >= 2 else 1
    if decoded is not None:
        out_shape = (jax.ShapeDtypeStruct((groups * rows, depth), decoded),)
    elif transpose:
        out_shape = (jax.ShapeDtypeStruct((groups * depth, rows), jnp.float8_e4m3fn),
                     jax.ShapeDtypeStruct((groups * depth, rows // MXFP8.depth), jnp.uint8))
    else:
        out_shape = (jax.ShapeDtypeStruct((rows, depth), jnp.float8_e4m3fn),
                     jax.ShapeDtypeStruct((rows, depth // MXFP8.depth), jnp.uint8))
    bound = jnp.reshape(jnp.asarray(period if live is None else live, jnp.int32), (1,))
    return launches.pallas_call(
        lambda x_ref, live_ref, *out_refs: _quantize(x_ref, live_ref, *out_refs, transpose=transpose,
                                                     rows=rows, period=period, tile=tile),
        out_shape=out_shape, grid=(pl.cdiv(groups * rows, tile[0]), pl.cdiv(depth, tile[1])),
        compiler_params=plgpu.CompilerParams(num_warps=warps, num_stages=1), interpret=interpret,
        name="mx_quantize" if decoded is None else "mx_dequantize",
    )(x.reshape(groups * rows, depth), bound)


def loaded(x_ref, live_ref, *, period: int, tile: tuple[int, int]) -> tuple[jax.Array, ...]:
    """A quantizing program's tile of `x_ref`'s rows (`_quantize`'s, `nvfp4_quantize._quantize`'s): its rows
    and columns, where both lie in the source, and its values in fp32, each matrix's rows (`period` of them)
    past `live_ref`'s bound read as zeros."""
    total, depth = x_ref.shape
    n = pl.program_id(0) * tile[0] + jnp.arange(tile[0])
    c = pl.program_id(1) * tile[1] + jnp.arange(tile[1])
    held = (n[:, None] < total) & (c[None, :] < depth)
    live = held & ((n % period) < live_ref[0])[:, None]
    return n, c, held, plgpu.load(x_ref.at[n[:, None], c[None, :]], mask=live, other=0).astype(jnp.float32)


def _quantize(x_ref, live_ref, codes_ref, scales_ref=None, *, transpose: bool, rows: int, period: int,
              tile: tuple[int, int]):
    """One program's tile: its blocks' scales and codes, stored where `launch` lays them (a transposed
    source's row `n` of group `n // rows` at column `n % rows` of that group's rows of `depth`), each matrix's
    rows (`period` of them) past `live_ref`'s bound read as zeros; with no `scales_ref`, `codes_ref` the
    values' (`decoded_launch`), stored where the source lies."""
    total, depth = x_ref.shape
    n, c, held, x = loaded(x_ref, live_ref, period=period, tile=tile)
    if scales_ref is None:
        values = _decoded(x, along=0 if transpose else 1, dtype=codes_ref.dtype)
        plgpu.store(codes_ref.at[n[:, None], c[None, :]], values, mask=held)
        return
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
