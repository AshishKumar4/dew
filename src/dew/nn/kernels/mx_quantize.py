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

from dew._rime import hooks as _rime_hooks, rows_dispatch
from dew._rime.composites import common as rime_common
from dew.nn.fake_quant import E4M3_MAX
from dew.nn.float_bits import exact_power2, largest_magnitude, raw_fields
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
    """One normalized quantization descriptor shared across admission (`QUANTIZE`/`declined`) and emission:
    source `dtype`, logical `(rows, depth)` (the hidden width when gated), `transpose`, `whole`, optional
    translated gated activation `prologue` (or `program_error` when untranslatable), `slices`, `tiled`,
    `kept_dtype`, and `scale_group_blocks`."""

    dtype: np.dtype
    rows: int
    depth: int
    transpose: bool
    whole: bool
    prologue: str | None = None
    program_error: str | None = None
    slices: tuple[int, ...] = ()
    tiled: bool = False
    kept_dtype: np.dtype | None = None
    scale_group_blocks: int = 1
    gathered: bool = False
    source_rows: int | None = None


def supports(format: str) -> tuple[Requirement[QuantizeCase], ...]:
    """What a quantization launch of `format`'s blocks needs (this one's, `nvfp4_quantize`'s): a GPU with
    E4M3 converts that Rime targets, a 16- or 32-bit float source, whole blocks along its blocks' axis
    (neither axis empty), the source whole, a gated activation one of Rime's element programs (a handoff:
    the activation then runs in XLA and its quantization is a launch of its own), and Rime's planner taking
    the launch (`declined`, `rows_dispatch.plan_refused`: a decline Rime's own reason under the row
    tracking the quantization's plan)."""
    from dew._rime.composites import rows as rime_rows

    block = {"mxfp8": MXFP8.depth, "nvfp4": 16}[format]

    def fit(case: QuantizeCase) -> bool:
        along = case.rows if case.transpose else case.depth
        return case.rows > 0 and case.depth > 0 and along % block == 0

    return (
        Requirement('capability', lambda case: generation.rime_at_least(8, 9),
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
        Requirement('gather', lambda case: not case.gathered or rime_rows.BLOCK_QUANTIZE_HAS_GATHER,
                    "the installed Rime wheel does not support gathered block quantization",
                    row=INHERENT, kind='handoff'),
        analysed('rime_plan', lambda case: rows_dispatch.plan_refused(
            functools.partial(declined, case, format), f"{format} quantization"), INHERENT),
    )


def _untranslatable(case: QuantizeCase) -> str | None:
    """Why Rime's element programs state none of `case`'s gated activation; None where they state it or
    where the source is quantized as it is."""
    return case.program_error


def _quantized(x, *rest, format: str, case: QuantizeCase):
    """A source's quantization as its launch makes it (`rime.block_quantize`), sharing `case`'s full
    normalized descriptor across admission and emission."""
    from dew._rime.composites import rows as rime_rows

    gather, scale = (rest[0], rest[1:]) if case.gathered else (None, rest)
    return rime_rows.block_quantize(
        x, format=format, transpose=case.transpose, tiled_scales=case.tiled, gather=gather,
        tensor_scale_buf=scale[0] if scale else None,
        prologue=case.prologue, input_parts=2 if case.prologue is not None else 1,
        kept_dtype=case.kept_dtype, scale_group_blocks=case.scale_group_blocks,
        slices=case.slices)


def declined(case: QuantizeCase, format: str, sm: str) -> str | None:
    """Why Rime's planner on `sm` declines `format`'s quantization of `case` (`rime_common.Launch.declined`);
    None where it takes it."""
    if case.program_error is not None:
        return case.program_error
    gather = (jax.ShapeDtypeStruct((case.rows,), jnp.int32),) if case.gathered else ()
    scale = (jax.ShapeDtypeStruct((), jnp.float32),) if format == "nvfp4" else ()
    src_rows = case.rows if case.source_rows is None else case.source_rows
    width = case.depth * 2 if case.prologue is not None else case.depth
    return rime_common.launch(
        _quantized, jax.ShapeDtypeStruct((src_rows, width), case.dtype), *gather, *scale,
        format=format, case=case).declined(sm)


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
    if not launched(QUANTIZE, x, transpose=transpose, tiled=tiled):
        return None
    return launch(jax.lax.stop_gradient(x), transpose=transpose, live=live, rounded_to=rounded_to,
                  tiled=tiled)


def quantized_gathered(x: jax.Array, gather: jax.Array, *,
                       tiled: bool = True) -> tuple[jax.Array, jax.Array] | None:
    """Transposed MXFP8 codes and tiled scales of `x[gather]` (OOB / negative indices zero-filled)
    directly from `x [M_src, C]` in one fused launch when admitted by `QUANTIZE`; None elsewhere."""
    from dew._rime.composites import rows as rime_rows

    if x.ndim != 2 or gather.ndim != 1 or not tiled or gather.shape[0] == 0:
        return None
    logical = jax.ShapeDtypeStruct((gather.shape[0], x.shape[1]), x.dtype)
    if not launched(QUANTIZE, logical, transpose=True, whole=launched_whole(x, gather),
                    tiled=tiled, gathered=True, source_rows=x.shape[0]):
        return None
    codes, scales = rime_rows.block_quantize(
        jax.lax.stop_gradient(x), gather=gather.astype(jnp.int32),
        format="mxfp8", transpose=True, tiled_scales=tiled)
    return codes, _scaled(scales)


def quantized_both(x: jax.Array, *, live: jax.Array | None = None, rounded_to=None,
                   tiled: tuple[bool, bool] = (False, False)
                   ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]] | None:
    """`x`'s MXFP8 codes and scales blocked along its last axis, then along its rows with the codes written
    transposed (`quantized`'s two orientations, each `tiled` as given), from one launch that reads `x` once,
    where the selector takes the launch for both; None where XLA's arithmetic does either."""
    if not all(launched(QUANTIZE, x, transpose=transpose, tiled=place)
               for transpose, place in zip((False, True), tiled, strict=True)):
        return None
    codes, scales, codes_t, scales_t = rime_quantized(
        jax.lax.stop_gradient(x), format="mxfp8", dual_orientation=True, tiled_scales=tiled[0],
        tiled_scales_col=tiled[1], live=live, rounded_to=rounded_to)
    return (codes, _scaled(scales)), (codes_t, _scaled(scales_t))


def quantize_case(x, *, transpose: bool, whole: bool | None = None,
                  gated: tuple | None = None, slices: tuple[int, ...] = (),
                  tiled: bool = False, kept_dtype: np.dtype | None = None,
                  scale_group_blocks: int = 1, source_dtype=None,
                  gathered: bool = False, source_rows: int | None = None) -> QuantizeCase:
    """Build one normalized `QuantizeCase` descriptor on `x`'s real logical domain."""
    rows = x.shape[-2] if transpose else math.prod(x.shape[:-1])
    depth = x.shape[-1] if x.ndim else 0
    norm_slices = tuple(int(i) for i in slices)
    norm_slices = () if (not norm_slices or norm_slices == (0,)) else norm_slices
    prologue: str | None = None
    program_error: str | None = None
    if gated is not None:
        activation, out_dtype = gated
        translated = gated_program(activation, out_dtype, tuple(x.shape))
        if isinstance(translated, str):
            prologue = translated
        else:
            program_error = str(translated)
    return QuantizeCase(
        jnp.dtype(x.dtype if source_dtype is None else source_dtype), rows, depth, transpose,
        launched_whole(x) if whole is None else whole, prologue, program_error, norm_slices, tiled,
        None if kept_dtype is None else jnp.dtype(kept_dtype), scale_group_blocks,
        gathered, source_rows)


def launched(op: Op[QuantizeCase], x, *, transpose: bool, whole: bool | None = None,
             gated: tuple | None = None, slices: tuple[int, ...] = (),
             tiled: bool = False, kept_dtype: np.dtype | None = None,
             scale_group_blocks: int = 1, gathered: bool = False,
             source_rows: int | None = None) -> bool:
    """Whether `op` (`QUANTIZE`, `nvfp4_quantize.QUANTIZE`) runs its launch on `x` (blocked along its rows
    with `transpose`, each group's), as its selector decides (`QuantizeCase`)."""
    if transpose and x.ndim < 2:
        return False
    case = quantize_case(x, transpose=transpose, whole=whole, gated=gated, slices=slices,
                         tiled=tiled, kept_dtype=kept_dtype, scale_group_blocks=scale_group_blocks,
                         gathered=gathered, source_rows=source_rows)
    return select(op, case).kernel == 'rime'


def rime_quantized(x: jax.Array, *sides: jax.Array, **attrs) -> tuple[jax.Array, ...]:
    """`rime_rows.block_quantize`'s outputs over `x` (`[..., rows, depth]`, or a 1D vector `[depth]`
    launched as `[1, depth]`) at `attrs`, laid as Dew reads them: the launch takes a matrix or a batch of
    them (`[B, rows, depth]`, `x`'s leading axes one), each output laid back at `x`'s leading axes, and a
    batch's scales in their block-scale tiles (`tiled_scales`, `tiled_scales_col`; the launch's 512 bytes a
    tile, in their order) as `formats.scales_tiled`'s `[..., rows / 128, depth / 128, 32, 16]`."""
    from dew._rime.composites import rows as rime_rows

    if x.ndim == 1:
        return tuple(each[0] for each in rime_rows.block_quantize(x[None, :], *sides, **attrs))

    lead = x.shape[:-2]
    batch = x.reshape(-1, *x.shape[-2:]) if len(lead) > 1 else x
    made = rime_rows.block_quantize(batch, *sides, **attrs)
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
                                   rounded_to=rounded_to)
    return codes, _scaled(scales)


def gated(joined: jax.Array, activation, *, out_dtype, tiled: bool = False, kept: bool = False,
          scale_group_blocks: int = 1, transpose: bool = False) -> tuple[jax.Array, ...] | None:
    """The MXFP8 codes and E8M0 scales of `activation(gate, up)` of a joined product `[..., rows, 2 *
    width]` (its gate's columns, then its up's) from one launch where the quantization's selector takes the
    activation's quantization (`QUANTIZE`, sharing one normalized descriptor across admission and emission);
    None where XLA's activation does, its quantization then its own."""
    width = joined.shape[-1] // 2
    hidden = jax.ShapeDtypeStruct((*joined.shape[:-1], width), jnp.dtype(out_dtype))
    if transpose and hidden.ndim < 2:
        return None
    along = hidden.shape[-2] if transpose else width
    if along % MXFP8.depth:
        return None
    whole_tiles = tiled and formats.whole_scale_tiles(hidden, MXFP8.depth, transpose=transpose)
    case = quantize_case(
        hidden, transpose=transpose, whole=launched_whole(joined), gated=(activation, out_dtype),
        tiled=whole_tiles, kept_dtype=jnp.dtype(out_dtype) if kept else None,
        scale_group_blocks=scale_group_blocks, source_dtype=joined.dtype)
    if select(QUANTIZE, case).kernel != 'rime':
        return None
    codes, scales, *values = gated_launch(
        jax.lax.stop_gradient(joined), activation, out_dtype=out_dtype, tiled=whole_tiles, kept=kept,
        scale_group_blocks=scale_group_blocks, transpose=transpose, program=case.prologue)
    return codes, formats.laid_scales(scales, tiled, whole_tiles), *values


_GATED: _rime_hooks.DerivedOnce[tuple[str | None, str | None]] = _rime_hooks.DerivedOnce(16)
"""Each gated activation its identity names translated at each domain (`gated_program`): its program's
text, or why none, never the exception that said so."""


def gated_program(activation, out_dtype, shape: tuple[int, ...]) -> str | ValueError:
    """The gated activation's element program over the joined product's halves, bound on its real logical
    domain `shape` so a shape-dependent activation reads the real half-width: each half's fp32 tile cast to
    `out_dtype`, the activation, its value cast to `out_dtype` again, traced once (`hooks.program_of`), the
    graph its captures are read from too, and once for an activation its identity names at each domain,
    context and the facts its trace read (`_GATED`); where none of Rime's states it, why
    (`hooks.Untranslatable`)."""
    dtype, domain = jnp.dtype(out_dtype), tuple(int(d) for d in shape)
    text, refusal = _GATED(activation, (dtype, domain), lambda: _gated_verdict(activation, dtype, domain))
    return _rime_hooks.Untranslatable(refusal) if text is None else text


_GATED_DYNAMIC = ("gated activation captures a dynamic, device, or non-scalar array operand, which a static "
                  "element program does not hold")
"""Why a gated activation capturing an operand a program cannot hold has no program."""


def _gated_verdict(activation, dtype: np.dtype, shape: tuple[int, ...]) -> tuple[str | None, str | None]:
    """`gated_program`'s program text, or why none, of `activation` traced once at `shape`."""
    def hidden(gate, up):
        return activation(gate.astype(dtype), up.astype(dtype)).astype(dtype)

    tile = jax.ShapeDtypeStruct(shape, jnp.float32)
    traced = jax.make_jaxpr(hidden)(tile, tile)
    if any(_rime_hooks.is_dynamic_capture(const) for const in traced.consts):
        return None, _GATED_DYNAMIC
    _, refusal = _rime_hooks.static_const_key(traced.consts)
    if refusal is not None:
        return None, refusal
    try:
        return _rime_hooks.program_of(traced, 2, (), ("rows", "columns"), (dtype,)).text, None
    except _rime_hooks.Untranslatable as untranslatable:
        return None, str(untranslatable)


def gated_launch(joined: jax.Array, activation, *, out_dtype, tiled: bool = False, kept: bool = False,
                 scale_group_blocks: int = 1, transpose: bool = False,
                 program: str | None = None) -> tuple[jax.Array, ...]:
    """`launch`'s quantization of `activation(gate, up)`, each value the activation of the joined product's
    gate and up columns (`joined`, `[..., rows, 2 * width]`) in `out_dtype`: one launch reading both halves
    of each row (`rime.block_quantize`'s prologue, `gated_program`), the activation never stored but where
    `kept`."""
    resolved = (
        gated_program(activation, out_dtype, (*joined.shape[:-1], joined.shape[-1] // 2))
        if program is None else program
    )
    assert isinstance(resolved, str), (
        "a gated launch's activation is one of Rime's element programs (`gated`)"
    )
    codes, scales, *hidden = rime_quantized(
        joined, format="mxfp8", transpose=transpose, tiled_scales=tiled, prologue=resolved, input_parts=2,
        kept_dtype=jnp.dtype(out_dtype) if kept else None, scale_group_blocks=scale_group_blocks)
    return codes, _scaled(scales), *hidden


def decoded_launch(x: jax.Array, *, transpose: bool, dtype) -> jax.Array:
    """`launch`'s quantization of `x`, its values stored in `x`'s layout in `dtype` (`MxFp8.decoded`'s
    arithmetic, each code times its block's scale) in place of its codes and scales: one launch, the
    codes never stored."""
    (made,) = rime_quantized(x, format="mxfp8", transpose=transpose, decoded_dtype=dtype)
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


def raised_coded(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A float32 array's E4M3 codes and E8M0 scale bytes (uint8), each 32 along its last axis under the power
    of two at or above its largest magnitude's 448th, so none saturates: `rime.block_quantize`'s meaning at
    `ceil_pow2_scale`, vLLM's `_mxfp8_block` (`models/inkling2/nvidia/ops/mxfp8.py` at 627372b04). A block of
    zeros stores byte 0 (2^-127)."""
    codes, stored = _raised(x)
    return codes.reshape(x.shape), stored.astype(jnp.uint8)[..., 0]


def _raised(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`raised_coded`'s codes in the blocks' shape and each block's scale bytes, kept along its last axis."""
    blocks = x.reshape(*x.shape[:-1], -1, MXFP8.depth)
    share = largest_magnitude(blocks, -1, keepdims=True) * np.float32(1 / E4M3_MAX)
    _, _, biased, fraction = raw_fields(share)
    stored = biased.astype(jnp.int32) + (fraction != 0)
    return e4m3(blocks * exact_power2(127 - stored, jnp.float32)), stored


def decoded(x: jax.Array, *, dtype, raised: bool = False) -> jax.Array:
    """A float32 array's values quantized (`_blocked`, or `raised_coded`'s rule where `raised`) and decoded in
    `dtype` (`formats.MxFp8.decoded`'s arithmetic): each code times its block's scale;
    `rime.block_quantize`'s decoded meaning."""
    codes, stored = _raised(x) if raised else _blocked(x)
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
