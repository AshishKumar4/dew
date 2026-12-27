"""Dew: an MXFP8 operand quantized in one launch (`launch`, Rime's `rime.block_quantize`): each 32 values'
E8M0 scale from their largest magnitude's exponent and their E4M3 codes, the blocks along the source's last
axis or, for a product that contracts the source's rows (a kernel gradient's tokens, a bank read
transposed), along its rows with the codes written transposed, as `formats.MxFp8.quantized` states the rule
(`coded`), whose XLA arithmetic takes a pass for the block maximum, another for the scale's select and
another for the codes' convert; a source a product and its kernel gradient both read coded in both
orientations by one launch reading it once (`quantized_both`); and a gated MLP's hidden activation of a
joined gate||up product quantized in the same one launch (`gated_launch`, the activation Rime's element
program over the product's two halves), never stored. Its selector (`QUANTIZE`) takes the launch where the
products it feeds run block-scaled (`takes_launch`), else XLA's arithmetic."""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from dew._rime import composites, rows_dispatch
from dew.nn.fake_quant import E4M3_MAX
from dew.nn.kernels import formats, generation
from dew.nn.kernels.generation import INHERENT, Choice
from dew.nn.kernels.product import MXFP8
from dew.nn.kernels.selection import Kernel, Op, Requirement, analysed, select
from dew.nn.sharding import launched_whole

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
    whether the blocks run along its rows (`transpose`), whether a launch reads it whole (`whole`), and
    where the source is a gated activation the launch would form from a joined product (`gated`), the
    activation and the dtype it is stored in (`gated`, None where the source is quantized as it is)."""

    dtype: np.dtype
    rows: int
    depth: int
    transpose: bool
    whole: bool
    gated: tuple | None = None
    slices: tuple[int, ...] = ()
    accurate: bool = False


def supports(format: str) -> tuple[Requirement[QuantizeCase], ...]:
    """What a quantization launch of `format`'s blocks needs (this one's, `nvfp4_quantize`'s): a GPU with
    E4M3 converts that Rime targets, a 16- or 32-bit float source, whole blocks along its blocks' axis
    (neither axis empty), the source whole, a gated activation one of Rime's element programs (a handoff:
    the activation then runs in XLA and its quantization is a launch of its own), and Rime's planner taking
    the launch (`declined`, `rows_dispatch.plan_refused`: a decline Rime's own reason under the row
    tracking the quantization's plan)."""
    block = {"mxfp8": MXFP8.depth, "nvfp4": 16}[format]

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
        Requirement('program', lambda case: _untranslatable(case) is None,
                    lambda case: f"Rime's element programs state none of the gated activation: "
                                 f"{_untranslatable(case)}", row=INHERENT, kind='handoff'),
        analysed('rime_plan', lambda case: rows_dispatch.plan_refused(
            functools.partial(declined, case, format), f"{format} quantization"), INHERENT),
    )


def _untranslatable(case: QuantizeCase) -> str | None:
    """Why Rime's element programs state none of `case`'s gated activation (`gated_program`); None where they
    state it, or where the source is quantized as it is."""
    if case.gated is None:
        return None
    program = gated_program(*case.gated)
    return None if isinstance(program, str) else str(program)


def _quantized(x, *scale, format: str, transpose: bool, slices: tuple[int, ...] = (),
               accurate: bool = False):
    """A source's quantization as its launch makes it (`rime.block_quantize`), an NVFP4 one's tensor scale
    beside it."""
    return composites.block_quantize(x, format=format, transpose=transpose,
                                     tensor_scale_buf=scale[0] if scale else None, slices=slices,
                                     accurate=accurate)


def declined(case: QuantizeCase, format: str, sm: str) -> str | None:
    """Why Rime's planner on `sm` declines `format`'s quantization of `case`'s source, a `[rows, depth]`
    source of its dtype (`composites.Launch.declined`); None where it takes it."""
    scale = (jax.ShapeDtypeStruct((), jnp.float32),) if format == "nvfp4" else ()
    return composites.launch(
        _quantized, jax.ShapeDtypeStruct((case.rows, case.depth), case.dtype), *scale,
        format=format, transpose=case.transpose, slices=case.slices, accurate=case.accurate).declined(sm)


SUPPORTS = supports("mxfp8")
"""What the MXFP8 launch needs of a quantization (`supports`)."""

QUANTIZE: Op[QuantizeCase] = Op(
    Choice.MX_QUANTIZE,
    (Kernel('rime', SUPPORTS, rime=True), Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if takes_launch(generation.device_generation()) else 'xla')
"""The MXFP8 quantization's selector: Rime's launch where the products it feeds run block-scaled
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
    return launch(jax.lax.stop_gradient(x), transpose=transpose, live=live, rounded_to=rounded_to,
                  tiled=tiled)


def quantized_both(x: jax.Array, *, live: jax.Array | None = None, rounded_to=None,
                   tiled: tuple[bool, bool] = (False, False)
                   ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]] | None:
    """`x`'s MXFP8 codes and scales blocked along its last axis, then along its rows with the codes written
    transposed (`quantized`'s two orientations, each `tiled` as given), from one launch that reads `x` once,
    where the selector takes the launch for both; None where XLA's arithmetic does either."""
    if not all(launched(QUANTIZE, x, transpose=transpose) for transpose in (False, True)):
        return None
    codes, scales, codes_t, scales_t = rime_quantized(
        jax.lax.stop_gradient(x), format="mxfp8", dual_orientation=True, tiled_scales=tiled[0],
        tiled_scales_col=tiled[1], live=live, rounded_to=rounded_to, accurate=_accurate())
    return (codes, _scaled(scales)), (codes_t, _scaled(scales_t))


def launched(op: Op[QuantizeCase], x, *, transpose: bool, whole: bool | None = None,
             gated: tuple | None = None, slices: tuple[int, ...] = ()) -> bool:
    """Whether `op` (`QUANTIZE`, `nvfp4_quantize.QUANTIZE`) runs its launch on `x` (blocked along its rows
    with `transpose`, each group's), as its selector decides (`QuantizeCase`); `whole`, whether the launch
    reads its source whole where `x` is a spec of what it quantizes (`launched_whole` of `x` where None);
    `gated`, where `x` is a gated activation the launch would form, the activation and its dtype."""
    if transpose and x.ndim < 2:
        return False
    rows = x.shape[-2] if transpose else math.prod(x.shape[:-1])
    norm_slices = tuple(int(i) for i in slices)
    norm_slices = () if (not norm_slices or norm_slices == (0,)) else norm_slices
    case = QuantizeCase(jnp.dtype(x.dtype), rows, x.shape[-1] if x.ndim else 0, transpose,
                        launched_whole(x) if whole is None else whole, gated, norm_slices, _accurate())
    return select(op, case).kernel == 'rime'


def _accurate() -> bool:
    """Whether the run's numerics take the accurate forms (`generation.numerics`), as the launch computes."""
    return generation.numerics().forms == "accurate"


def rime_quantized(x: jax.Array, *sides: jax.Array, **attrs) -> tuple[jax.Array, ...]:
    """`composites.block_quantize`'s outputs over `x` (`[..., rows, depth]`, or a 1D vector `[depth]`
    launched as `[1, depth]`) at `attrs`, laid as Dew reads them: the launch takes a matrix or a batch of
    them (`[B, rows, depth]`, `x`'s leading axes one), each output laid back at `x`'s leading axes, and a
    batch's scales in their block-scale tiles (`tiled_scales`, `tiled_scales_col`; the launch's 512 bytes a
    tile, in their order) as `formats.scales_tiled`'s `[..., rows / 128, depth / 128, 32, 16]`."""
    if x.ndim == 1:
        return tuple(each[0] for each in composites.block_quantize(x[None, :], *sides, **attrs))

    lead = x.shape[:-2]
    batch = x.reshape(-1, *x.shape[-2:]) if len(lead) > 1 else x
    made = composites.block_quantize(batch, *sides, **attrs)
    tiled = {1} if attrs.get("tiled_scales") else set()
    tiled |= {3} if attrs.get("dual_orientation") and attrs.get("tiled_scales_col") else set()

    def laid(at: int, each: jax.Array) -> jax.Array:
        if not lead:
            return each
        tail = (*each.shape[1:-1], *formats.scale_tile().shape) if at in tiled else each.shape[1:]
        return each.reshape(*lead, *tail)

    return tuple(laid(at, each) for at, each in enumerate(made))


def _scaled(scales: jax.Array) -> jax.Array:
    """Scale bytes (uint8) as MXFP8's E8M0 scales."""
    return jax.lax.bitcast_convert_type(scales, MXFP8.scale)


def launch(x: jax.Array, *, transpose: bool, live: jax.Array | None = None, rounded_to=None,
           tiled: bool = False) -> tuple[jax.Array, jax.Array]:
    """Rime's launch over `x` (`[..., rows, depth]`, `rime.block_quantize`): codes float8_e4m3fn and scales
    float8_e8m0fnu, `x`'s shape and `[..., depth / 32]`, or with `transpose` blocked along its rows,
    `[..., depth, rows]` and `[..., depth, rows / 32]`. `live`, an int32 scalar: each group's rows from it
    on read as zeros, every row read where None. `rounded_to`, a dtype each value is rounded to as it is
    read (a wider master's compute values), none where None. `tiled`, the scales stored in their block-scale
    tiles (`formats.scales_tiled`'s shape) as the products read them."""
    codes, scales = rime_quantized(x, format="mxfp8", transpose=transpose, tiled_scales=tiled, live=live,
                                   rounded_to=rounded_to, accurate=_accurate())
    return codes, _scaled(scales)


def gated(joined: jax.Array, activation, *, out_dtype, tiled: bool = False, kept: bool = False,
          scale_group_blocks: int = 1, transpose: bool = False) -> tuple[jax.Array, ...] | None:
    """The MXFP8 codes and E8M0 scales of `activation(gate, up)` of a joined product `[..., rows, 2 *
    width]` (its gate's columns, then its up's) from one launch where the quantization's selector takes the
    activation's quantization (`QUANTIZE`, the activation's shape and dtype its case, and whether Rime's
    element programs state it, `gated_program`), as `formats.MxFp8.gated` lays them, and where `kept` the
    activation itself (`gated_launch`'s); None where XLA's activation does, its quantization then its own.
    Its derivative is zero, a rounding's: the launch reads `joined` past a gradient stop."""
    width = joined.shape[-1] // 2
    hidden = jax.ShapeDtypeStruct((*joined.shape[:-1], width), jnp.dtype(out_dtype))
    along = hidden.shape[-2] if transpose else width
    if along % MXFP8.depth or not launched(QUANTIZE, hidden, transpose=transpose,
                                            whole=launched_whole(joined), gated=(activation, out_dtype)):
        return None
    whole = tiled and formats.whole_scale_tiles(hidden, MXFP8.depth, transpose=transpose)
    codes, scales, *values = gated_launch(
        jax.lax.stop_gradient(joined), activation, out_dtype=out_dtype, tiled=whole, kept=kept,
        scale_group_blocks=scale_group_blocks, transpose=transpose)
    return codes, formats.laid_scales(scales, tiled, whole), *values


@functools.lru_cache(maxsize=256)
def gated_program(activation, out_dtype) -> str | ValueError:
    """The gated activation's element program over the joined product's halves (`hooks.program`, its two
    lanes the gate's and the up's in fp32, its output the activation stored in `out_dtype`), once an
    activation and dtype; where none of Rime's states it, why (`hooks.Untranslatable`)."""
    from dew._rime import hooks

    dtype = jnp.dtype(out_dtype)

    def hidden(gate, up):
        return activation(gate.astype(dtype), up.astype(dtype)).astype(dtype)

    try:
        return hooks.program(hidden, 2, (), ("rows", "columns"), jnp.float32, (dtype,)).text
    except hooks.Untranslatable as untranslatable:
        return untranslatable


def gated_launch(joined: jax.Array, activation, *, out_dtype, tiled: bool = False, kept: bool = False,
                 scale_group_blocks: int = 1, transpose: bool = False) -> tuple[jax.Array, ...]:
    """`launch`'s quantization of `activation(gate, up)`, each value the activation of the joined product's
    gate and up columns (`joined`, `[..., rows, 2 * width]`) in `out_dtype` (a gated MLP's hidden activation
    as its layer stores it, `activations.gated_product`'s): one launch reading both halves of each row
    (`rime.block_quantize`'s prologue, `gated_program`), the activation never stored but where `kept`.
    Codes `[..., rows, width]`, scales `[..., rows, width / 32]` or, `tiled`, in their block-scale tiles;
    where `kept`, the activation `[..., rows, width]` in `out_dtype` too, stored by the same launch (a gated
    MLP's hidden activation a remat policy names, row 17029). `scale_group_blocks` 4 shares one
    power-of-two scale across four blocks (the blockwise recipe's grouped down product's,
    `grouped_coded`). With `transpose`, block along tokens for the down weight gradient."""
    program = gated_program(activation, out_dtype)
    assert isinstance(program, str), "a gated launch's activation is one of Rime's element programs (`gated`)"
    codes, scales, *hidden = rime_quantized(
        joined, format="mxfp8", transpose=transpose, tiled_scales=tiled, prologue=program, input_parts=2,
        kept_dtype=jnp.dtype(out_dtype) if kept else None, scale_group_blocks=scale_group_blocks,
        accurate=_accurate())
    return codes, _scaled(scales), *hidden


def decoded_launch(x: jax.Array, *, transpose: bool, dtype) -> jax.Array:
    """`launch`'s quantization of `x`, its values stored in `x`'s layout in `dtype` (`MxFp8.decoded`'s
    arithmetic, each code times its block's scale) in place of its codes and scales: one launch, the
    codes never stored."""
    (made,) = rime_quantized(x, format="mxfp8", transpose=transpose, decoded_dtype=dtype,
                             accurate=_accurate())
    return made


def coded(x: jax.Array, rounded_to: np.dtype | None = None) -> tuple[jax.Array, jax.Array]:
    """A float32 array's E4M3 codes and E8M0 scale bytes (uint8), its blocks of 32 along its last axis
    (`_blocked`), each value first rounded to `rounded_to` where given: `rime.block_quantize`'s meaning."""
    if rounded_to is not None:
        x = x.astype(rounded_to).astype(jnp.float32)
    codes, stored = _blocked(x)
    return codes.reshape(x.shape), stored.astype(jnp.uint8).squeeze(-1)


def grouped_coded(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A float32 array's E4M3 codes and E8M0 scale bytes (uint8) a block of 32, each four blocks along its
    last axis sharing one power-of-two scale (the blockwise recipe's 128-value groups,
    `quantized.blockwise_tile`): `rime.block_quantize`'s meaning at four blocks a scale."""
    from dew.nn.kernels._gemm.quantized import blockwise_tile
    from dew.nn.kernels.product import SCALE_DEPTH
    from dew.nn.kernels.projections import _mx_scale_bytes

    codes, scales = blockwise_tile(x.reshape(-1, SCALE_DEPTH), e4m3)
    rows = math.prod(x.shape[:-1])
    return codes.reshape(x.shape), _mx_scale_bytes(scales.reshape(rows, -1), 1).reshape(*x.shape[:-1], -1)


def decoded(x: jax.Array, *, dtype) -> jax.Array:
    """A float32 array's values quantized (`_blocked`) and decoded in `dtype` (`formats.MxFp8.decoded`'s
    arithmetic): each code times its block's scale; `rime.block_quantize`'s decoded meaning."""
    codes, stored = _blocked(x)
    held = stored.astype(jnp.int32)
    exponent, invalid = (jnp.broadcast_to(each, codes.shape) for each in (held - 127, held == 0xFF))
    return formats._mxfp8_decoded(dtype, codes, exponent, invalid).reshape(x.shape)


def _blocked(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A float32 array's blocks of 32 along its last axis: their E4M3 codes in the blocks' shape and each
    block's scale bytes, kept along its last axis (`formats.mxfp8_normalized`); past 448 a value saturates
    there, as the CUDA convert's satfinite does, and a NaN stays one."""
    blocks, axis = formats._source_blocks(x, MXFP8.depth, transpose=False)
    scaled, stored = formats.mxfp8_normalized(blocks, axis, jnp.float32)
    return e4m3(scaled), stored


def e4m3(values: jax.Array) -> jax.Array:
    """Saturating E4M3 conversion, including NVFP4's block scales."""
    return jnp.clip(values, -E4M3_MAX, E4M3_MAX).astype(jnp.float8_e4m3fn)
