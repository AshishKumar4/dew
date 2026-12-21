"""Dew: an MXFP8 operand quantized in one launch (`launch`): each 32 values' E8M0 scale from their largest
magnitude's exponent and their E4M3 codes, the blocks along the source's last axis or, for a product that
contracts the source's rows (a kernel gradient's tokens, a bank read transposed), along its rows with the
codes written transposed, as `formats.MxFp8.quantized` states the rule, whose XLA arithmetic takes a pass
for the block maximum, another for the scale's select and another for the codes' convert; and a gated MLP's
hidden activation of a joined gate||up product quantized in the same one launch (`gated_launch`), never
stored. Its selector (`QUANTIZE`) takes the launch where the products it feeds run block-scaled
(`takes_launch`), else XLA's arithmetic."""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.fake_quant import E4M3_MAX
from dew.nn.kernels import formats, generation
from dew.nn.kernels.generation import INHERENT, Choice
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.kernels.templates.gemm import launched_whole
from dew.nn.kernels.templates.product import MXFP8

DTYPES = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32))
"""The sources the launch reads, each exact in float32, its arithmetic's width."""

def takes_launch(generation_name: str) -> bool:
    """Whether the quantization's default is the launch on a device of `generation_name`: one whose tensor
    instructions read block-scaled operands (`targets.Architecture.block_scales`), where the MX products the
    codes feed run on the template, its bytes XLA's passes' (a B300's receipt measured it faster than those
    passes, its family's first). Elsewhere XLA's stays the default and the launch runs where a call names
    it."""
    from dew.nn.kernels import targets

    found = targets.architecture(generation_name)
    return found is not None and found.block_scales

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
    lambda case: 'pallas' if takes_launch(generation.device_generation()) else 'xla')
"""The MXFP8 quantization's selector: the launch where the products it feeds run block-scaled
(`takes_launch`) or a call names it, else XLA's passes (`formats.MxFp8.quantized`)."""


def quantized(x: jax.Array, *, transpose: bool, live: jax.Array | None = None, rounded_to=None,
              tiled: bool = False) -> tuple[jax.Array, jax.Array] | None:
    """`x`'s MXFP8 codes and E8M0 scales from the launch where its selector takes it, as
    `formats.MxFp8.quantized` lays them (its `live`, the bound past which `x`'s rows read as zeros; its
    `rounded_to`, the dtype each value is first rounded to; its `tiled`, the scales in their block-scale
    tiles); None where XLA's arithmetic does. Its derivative is zero, a rounding's: the launch reads `x` past
    a gradient stop."""
    if not launched(QUANTIZE, x, transpose=transpose):
        return None
    return launch(jax.lax.stop_gradient(x), transpose=transpose, interpret=interpreted(), live=live,
                  rounded_to=rounded_to, tiled=tiled)


def launched(op: Op[QuantizeCase], x, *, transpose: bool, whole: bool | None = None) -> bool:
    """Whether `op` (`QUANTIZE`, `nvfp4_quantize.QUANTIZE`) runs its launch on `x` (blocked along its rows
    with `transpose`, each group's), as its selector decides (`QuantizeCase`); `whole`, whether the launch
    reads its source whole where `x` is a spec of what it quantizes (`launched_whole` of `x` where None)."""
    if transpose and x.ndim < 2:
        return False
    rows = x.shape[-2] if transpose else math.prod(x.shape[:-1])
    case = QuantizeCase(jnp.dtype(x.dtype), rows, x.shape[-1] if x.ndim else 0, transpose,
                        launched_whole(x) if whole is None else whole)
    return select(op, case).kernel == 'pallas'


def interpreted() -> bool:
    """Whether a quantization launch interprets: where its call is placed off a GPU (a CPU's check of an
    assumed GPU runs it there)."""
    return generation.placed_platform() != 'gpu'


def launch(x: jax.Array, *, transpose: bool, interpret: bool, tile: tuple[int, int] | None = None,
           warps: int | None = None, live: jax.Array | None = None, rounded_to=None,
           tiled: bool = False) -> tuple[jax.Array, jax.Array]:
    """The launch over `x` (`[..., rows, depth]`) at `tile` and `warps`, where None the tile the register
    budget holds (`rows.block_shape`) on a warpgroup: codes float8_e4m3fn and scales
    float8_e8m0fnu, `x`'s shape and `[..., depth / 32]`, or with `transpose` blocked along its rows,
    `[..., depth, rows]` and `[..., depth, rows / 32]`; interpreted by Pallas where `interpret`. `live`, an
    int32 scalar: each group's rows from it on read as zeros, every row read where None. `rounded_to`, a
    dtype each value is rounded to as it is read (a wider master's compute values), none where None.
    `tiled`, the scales stored in their block-scale tiles (`mosaic_sm100.scales_tiled`'s shape) as the
    products read them. The shared block map (`rows.map_blocks`) walks its blocks of 32 along the source's
    columns or, transposed, its rows."""
    if live is None and rounded_to is None and x.dtype in DTYPES:
        lead = x.shape[:-1]
        depth = x.shape[-1]
        rows_2d = math.prod(lead)
        if (not transpose and rows_2d > 0 and depth > 0 and depth % MXFP8.depth == 0
                and (not tiled or (x.ndim == 2 and rows_2d % 128 == 0 and depth % 128 == 0))):
            from dew._rime import composites

            accurate = generation.numerics().forms == "accurate"
            codes, scales = composites.block_quantize(
                x.reshape(rows_2d, depth), format="mxfp8", transpose=False, tiled_scales=tiled,
                accurate=accurate)
            codes = codes.reshape(x.shape)
            if not tiled:
                scales = scales.reshape(*lead, depth // MXFP8.depth)
            return codes, jax.lax.bitcast_convert_type(scales, MXFP8.scale)
        if (transpose and x.ndim == 2 and x.shape[0] > 0 and x.shape[1] > 0
                and x.shape[0] % MXFP8.depth == 0
                and (not tiled or (x.shape[1] % 128 == 0 and x.shape[0] % 128 == 0))):
            from dew._rime import composites

            accurate = generation.numerics().forms == "accurate"
            codes, scales = composites.block_quantize(
                x, format="mxfp8", transpose=True, tiled_scales=tiled, accurate=accurate)
            return codes, jax.lax.bitcast_convert_type(scales, MXFP8.scale)
    from dew.nn.kernels.templates import rows

    coded = _coded if rounded_to is None else functools.partial(_coded, rounded_to=jnp.dtype(rounded_to))
    codes, scales = rows.map_blocks(x, coded, block=MXFP8.depth,
                                    name="mx_quantize", transpose=transpose, interpret=interpret,
                                    code_dtype=jnp.float8_e4m3fn, live=live, tile=tile, warps=warps,
                                    tiled=tiled)
    return codes, jax.lax.bitcast_convert_type(scales, MXFP8.scale)


def gated(joined: jax.Array, activation, *, out_dtype, tiled: bool = False, kept: bool = False, codec=None,
          transpose: bool = False) -> tuple[jax.Array, ...] | None:
    """The MXFP8 codes and E8M0 scales of `activation(gate, up)` of a joined product `[..., rows, 2 *
    width]` (its gate's columns, then its up's) from one launch where the quantization's selector takes the
    activation's quantization (`QUANTIZE`, the activation's shape and dtype its case), as
    `formats.MxFp8.gated` lays them, and where `kept` the activation itself (`gated_launch`'s); None where
    XLA's activation and its quantization do. Its derivative is zero, a rounding's: the launch reads `joined`
    past a gradient stop."""
    width = joined.shape[-1] // 2
    hidden = jax.ShapeDtypeStruct((*joined.shape[:-1], width), jnp.dtype(out_dtype))
    along = hidden.shape[-2] if transpose else width
    if along % MXFP8.depth or not launched(QUANTIZE, hidden, transpose=transpose,
                                            whole=launched_whole(joined)):
        return None
    whole = tiled and formats.whole_scale_tiles(hidden, MXFP8.depth, transpose=transpose)
    codes, scales, *values = gated_launch(
        jax.lax.stop_gradient(joined), activation, out_dtype=out_dtype, interpret=interpreted(),
        tiled=whole, kept=kept, codec=codec, transpose=transpose)
    return codes, formats.laid_scales(scales, tiled, whole), *values


def gated_launch(joined: jax.Array, activation, *, out_dtype, interpret: bool, tiled: bool = False,
                 tile: tuple[int, int] | None = None, warps: int | None = None, kept: bool = False,
                 codec=None, transpose: bool = False) -> tuple[jax.Array, ...]:
    """`launch`'s quantization of `activation(gate, up)`, each value the activation of the joined product's
    gate and up columns (`joined`, `[..., rows, 2 * width]`) in `out_dtype` (a gated MLP's hidden activation
    as its layer stores it, `activations.gated_product`'s): one launch reading both halves of each tile
    (`rows.map_blocks`' `parts`), the activation never stored but where `kept`. Codes `[..., rows, width]`,
    scales `[..., rows, width / 32]` or, `tiled`, in their block-scale tiles; where `kept`, the activation
    `[..., rows, width]` in `out_dtype` too, stored by the same launch (`map_blocks`' `kept`: a gated MLP's
    hidden activation a remat policy names, row 17029). A recipe can supply its own `codec` returning
    these same E4M3 codes and E8M0 scale bytes, as the blockwise recipe does for a grouped down product.
    With `transpose`, block along tokens for the down weight gradient, keeping whole codec
    groups on the tile's reduction axis in both orientations."""
    dtype = jnp.dtype(out_dtype)
    if (codec is None and not transpose and dtype == joined.dtype and joined.dtype in DTYPES
            and getattr(activation, "__name__", "") == "swiglu"):
        lead = joined.shape[:-1]
        rows_2d = math.prod(lead)
        width = joined.shape[-1] // 2
        if (rows_2d > 0 and width > 0 and width % MXFP8.depth == 0
                and (not tiled or (joined.ndim == 2 and rows_2d % 128 == 0 and width % 128 == 0))):
            from dew._rime import composites

            accurate = generation.numerics().forms == "accurate"
            codes, scales, *hidden = composites.block_quantize(
                joined.reshape(rows_2d, joined.shape[-1]), format="mxfp8", transpose=False,
                tiled_scales=tiled, fused_gated_swiglu=True, keep_activation=kept, accurate=accurate)
            codes = codes.reshape(*lead, width)
            if not tiled:
                scales = scales.reshape(*lead, width // MXFP8.depth)
            hidden_out = [h.reshape(*lead, width) for h in hidden]
            return codes, jax.lax.bitcast_convert_type(scales, MXFP8.scale), *hidden_out
    from dew.nn.kernels.templates import rows

    encode = _coded if codec is None else codec
    if transpose and tile is None:
        height, width = rows.block_shape(MXFP8.depth)
        tile = width, height

    def coded(gate, up):
        hidden = activation(gate.astype(dtype), up.astype(dtype)).astype(dtype)
        return (*encode(hidden.astype(jnp.float32)), *((hidden,) if kept else ()))

    codes, scales, *hidden = rows.map_blocks(joined, coded, block=MXFP8.depth, name="mx_gated_quantize",
                                             transpose=transpose, interpret=interpret,
                                             code_dtype=jnp.float8_e4m3fn, tile=tile, warps=warps,
                                             tiled=tiled, parts=2, kept=dtype if kept else None)
    return codes, jax.lax.bitcast_convert_type(scales, MXFP8.scale), *hidden


def decoded_launch(x: jax.Array, *, transpose: bool, interpret: bool, dtype,
                   tile: tuple[int, int] | None = None, warps: int | None = None) -> jax.Array:
    """`launch`'s quantization of `x`, its values stored in `x`'s layout in `dtype` (`MxFp8.decoded`'s
    arithmetic, each code times its block's scale) in place of its codes and scales."""
    from dew.nn.kernels.templates import rows

    return rows.map_blocks(x, lambda values: _decoded(values, dtype=jnp.dtype(dtype)), block=MXFP8.depth,
                           name="mx_dequantize", transpose=transpose, interpret=interpret,
                           code_dtype=jnp.dtype(dtype), decoded=True, tile=tile, warps=warps)


def _coded(x: jax.Array, rounded_to: np.dtype | None = None) -> tuple[jax.Array, jax.Array]:
    """A float32 tile's E4M3 codes and E8M0 scale bytes (uint8), its blocks of 32 along its last axis
    (`_blocked`), each value first rounded to `rounded_to` where given."""
    if rounded_to is not None:
        x = x.astype(rounded_to).astype(jnp.float32)
    codes, stored = _blocked(x)
    return codes.reshape(x.shape), stored.astype(jnp.uint8).squeeze(-1)


def _decoded(x: jax.Array, *, dtype) -> jax.Array:
    """A float32 tile's values quantized (`_blocked`) and decoded in `dtype` (`formats.MxFp8.decoded`'s
    arithmetic): each code times its block's scale."""
    codes, stored = _blocked(x)
    held = stored.astype(jnp.int32)
    exponent, invalid = (jnp.broadcast_to(each, codes.shape) for each in (held - 127, held == 0xFF))
    return formats._mxfp8_decoded(dtype, codes, exponent, invalid).reshape(x.shape)


def _blocked(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A float32 tile's blocks of 32 along its last axis (the shared block map's orientation): their E4M3
    codes in the blocks' shape and each block's scale bytes, kept along its last axis (`formats.
    mxfp8_normalized`); past 448 a value saturates there, as the CUDA convert's satfinite does, and a NaN
    stays one."""
    blocks, axis = formats._source_blocks(x, MXFP8.depth, transpose=False)
    scaled, stored = formats.mxfp8_normalized(blocks, axis, jnp.float32)
    return e4m3(scaled), stored


def e4m3(values: jax.Array) -> jax.Array:
    """Saturating E4M3 conversion for a block map, including its NVFP4 block scales."""
    return jnp.clip(values, -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn)
