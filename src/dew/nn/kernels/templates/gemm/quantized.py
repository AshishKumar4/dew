"""GEMM output quantization epilogues (`bits.encode_form`, rows 8547, 12037): inline PTX encoding of fp32
accumulators directly into FP8 (`E4M3`/`E5M2`), block-scaled MXFP8 (`formats.MxFp8`, 32-column E8M0 scales),
or block-scaled NVFP4 (`formats.NvFp4Block`, 16-column E4M3 scales at a supplied `tensor_scale`) using pure
2D register ops that lower across sm80/sm90/sm100/TPU."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import math
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike

from dew.algebra import bits
from dew.nn.float_bits import largest_magnitude, magnitude_words
from dew.nn.kernels import launches
from dew.nn.kernels.templates import inline_forms, product as product_formats

if TYPE_CHECKING:
    from dew.nn.kernels.formats import MxFp8, NvFp4Block

_EPILOGUE_LAYOUT: contextvars.ContextVar[Any] = contextvars.ContextVar("gemm_epilogue_layout", default=None)
"""Active GPU accumulator register layout while tracing a compiled GEMM epilogue (`encode_tile`)."""

_MINIFLOAT_DTYPES = {bits.E4M3: jnp.dtype(jnp.float8_e4m3fn), bits.E5M2: jnp.dtype(jnp.float8_e5m2)}


def minifloat_dtype(minifloat: bits.Minifloat) -> jnp.dtype:
    """Storage float8 dtype for `minifloat` (`bits.E4M3` -> `float8_e4m3fn`, `bits.E5M2` -> `float8_e5m2`)."""
    if minifloat not in _MINIFLOAT_DTYPES:
        raise ValueError(f"unsupported FP8 minifloat {minifloat}")
    return _MINIFLOAT_DTYPES[minifloat]

@contextlib.contextmanager
def epilogue_layout(layout):
    """Bind `layout` as the active compiled-epilogue register layout for `encode_tile` (row 8547)."""
    token = _EPILOGUE_LAYOUT.set(layout)
    try:
        yield
    finally:
        _EPILOGUE_LAYOUT.reset(token)


def epilogue_register_layout():
    """The accumulator register layout a compiled GEMM epilogue is being traced in (`epilogue_layout`), None
    outside one."""
    return _EPILOGUE_LAYOUT.get()


def encode_tile(x: jax.Array, minifloat: bits.Minifloat) -> jax.Array:
    """Encode fp32 tile `x` into `minifloat` codes via `bits.encode_form`, each code its byte (uint8): inline
    PTX (`inline_forms.registers`) inside a compiled GPU epilogue, or `BitForm.traced` when interpreted or
    running outside a GPU kernel (row 8547). A launch stores a code as its byte and its caller views the
    bytes as the minifloat (`gemm_quantized`, `minifloat_dtype`): a float8 value in an A100's kernel
    (its codes bitcast to `float8_e4m3fn` and stored so) crashed the plugin's LLVM NVPTX code generation
    (`GpuModuleToAssemblyPass`, SIGSEGV) where the same codes stored as bytes compile (row 14235)."""
    words = jax.lax.bitcast_convert_type(x.astype(jnp.float32), jnp.uint32)
    form = bits.encode_form(minifloat)
    layout = _EPILOGUE_LAYOUT.get() if launches.interpreting() is False else None
    return (form.traced(words)[0] if layout is None
            else inline_forms.registers(form, words, layout)[0]).astype(jnp.uint8)


def _block_max(acc: jax.Array, block: int) -> jax.Array:
    """Per-row maximum of `|acc|` over each `block`-column group, broadcast back to `acc.shape`, each
    block's largest magnitude read on its words as every quantizer reads it (`float_bits.magnitude_words`):
    a subnormal, an infinity and a NaN alike on every platform, in a kernel or out (a kernel's arm that
    reduced float magnitudes did not). Within a kernel (or for a tile of no whole blocks, a launch
    identity's probe of a narrower one) one row reduction a block (`_blocks_reduced`), elsewhere one
    reduction of the blocks' view (`float_bits.largest_magnitude`)."""
    rows, columns = acc.shape
    if _EPILOGUE_LAYOUT.get() is None and columns % block == 0:
        return jnp.repeat(largest_magnitude(acc.reshape(rows, columns // block, block), -1), block, axis=1)
    words = magnitude_words(acc)
    peaks = jnp.zeros_like(words)
    for start, peak in zip(range(0, columns, block), _blocks_reduced(words, block, words.dtype.type(0)),
                           strict=True):
        peaks = jnp.where(_in_columns(acc.shape, start, start + block),
                          jax.lax.broadcast_in_dim(peak, acc.shape, (0,)), peaks)
    return jax.lax.bitcast_convert_type(peaks, acc.dtype)


def _in_columns(shape: tuple[int, ...], start: int, stop: int) -> jax.Array:
    """Whether each column of a tile of `shape` is in `[start, stop)`: its column's iota against constants of
    the trace, as a warpgroup's accumulator layouts lower it."""
    column = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    return (column >= start) & (column < stop)


def block_spans(columns: int, block: int, sliced: int) -> Iterator[tuple[int, int, int, int]]:
    """Each `block`-column group of a `columns`-wide chunk as `(start, stop, low, high)`: its columns
    `[start, stop)`, within the slices of the accumulator they touch, `[low, high)`, whole `sliced` columns
    (`Issuer.sliced_columns`: its register fragments', a selection of the registers holding them), its
    boundary fragments with it (a three-column block's 8-column fragment, or two where it crosses one)."""
    for start in range(0, columns, block):
        stop = start + block
        yield start, stop, start - start % sliced, min(columns, -(-stop // sliced) * sliced)


def _blocks_reduced(values: jax.Array, block: int, fill: jax.Array, reduce=jnp.max,
                    sliced: int | None = None) -> Iterator[jax.Array]:
    """Each `block`-column group's row reduction (`reduce`: maxima, or sums with a `fill` of zero) of `values`
    (`[rows, columns]`), in turn: one row reduction a group over the slices its columns touch (`block_spans`,
    of `sliced` columns: the whole chunk where None), a slice's columns outside its range `fill`
    (`_in_columns`), the form Mosaic GPU lowers in a warpgroup's accumulator layouts (tcgen05's and
    WGMMA's), where a reshape to the blocks and its transpose has no lowering (row 12721); a group of whole
    slices, their reduction alone. Yielded a group at a time, so a writer stores each as it comes and holds
    one group's slices and reduction, not every group's (`BlockRows`): a mask over the whole chunk a group
    held a chunk a group (a B200's three-head indexer sums spilled 5 KB a thread at every tile)."""
    columns = values.shape[1]
    for start, stop, low, high in block_spans(columns, block, sliced or columns):
        span = values if (low, high) == (0, columns) else values[:, low:high]
        if (low, high) != (start, stop):
            span = jnp.where(_in_columns(span.shape, start - low, stop - low), span, fill)
        yield reduce(span, axis=1)


def written_registers(outputs: tuple, share: int, chunk: int) -> int:
    """The fp32 registers a consumer thread holds past its chunk's values while its staged `outputs`
    (`outputs`'s) are written, at a `share` of rows by `chunk` columns staged at once: the most any block
    rows' writer forms (`BlockRows.registers`), none for another output."""
    from dew.nn.kernels.templates import stores

    return max((output.write.registers(share, chunk, output.divisor) for output in outputs
                if isinstance(output, stores.Output) and isinstance(output.write, BlockRows)), default=0)


def _divided(numerator: jax.Array | float, denominator: jax.Array | float) -> jax.Array:
    """The IEEE fp32 quotient of a tile by one of its shape, of a tile by a constant or of a constant by a
    tile (an encode scale's one over its tensor scale): PTX's `div.rn.f32` inline in a compiled GPU epilogue
    (`inline_forms.quotients`, one instruction where the software rule issued dozens an element), the
    software rule elsewhere (`precision.lowered_divide`: XLA's arms, interpreted or not, whose own division a
    CPU flushes and a GPU approximates; row 4023), the same quotient."""
    from dew.nn.precision import lowered_divide

    layout = _EPILOGUE_LAYOUT.get() if launches.interpreting() is False else None
    if layout is None:
        return lowered_divide(jnp.asarray(numerator, jnp.float32), jnp.asarray(denominator, jnp.float32),
                              jnp.int32(0))
    return inline_forms.quotients(numerator, denominator, layout)


def _quantized_epilogue(minifloat: bits.Minifloat, acc: jax.Array,
                        scale: jax.Array | None = None) -> jax.Array:
    if scale is None:
        return encode_tile(acc, minifloat)
    s = jax.lax.broadcast_in_dim(scale, acc.shape, (0,)) if scale.ndim == 1 else scale
    return encode_tile(_divided(acc, s), minifloat)


@dataclasses.dataclass(frozen=True)
class BlockCodec:
    """A recipe's quantizing epilogue (`encode`): each row's each `block` columns their own codes and scale
    (an entry's own where `block` is 1), so a launch's fragment of whole blocks computes that fragment of
    its whole program and binds it as it is (`locality.bound`, `rows_local`), its inline-PTX encode no
    restriction traces."""

    encode: Callable
    block: int
    rows_local: ClassVar[bool] = True

    def __call__(self, *arrays):
        return self.encode(*arrays)


def _nvfp4_quantize_epilogue(acc: jax.Array, tensor_scale: jax.Array) -> tuple[jax.Array, jax.Array]:
    """GEMM epilogue quantizing each 16-column block of fp32 `acc` (`[rows, cols]`, `cols % 16 == 0`) to
    E2M1 nibbles and E4M3 block scales (broadcast over each 16-column block), each code its byte (uint8,
    `encode_tile`; the caller's view `float8_e4m3fn`, `gemm_quantized`) via
    `bits.encode_form` inline PTX and IEEE division (`_divided`), bitwise matching
    `formats.NvFp4Block.quantized` at `tensor_scale` (rows 8547, 12037): under the run's fast forms
    Transformer Engine's arithmetic (`_nvfp4_fast_epilogue`), else the exact rule."""
    from dew.nn.fake_quant import E2M1_MAX

    block_max = _block_max(acc, product_formats.NVFP4.depth)
    ts_in = tensor_scale.astype(jnp.float32)
    ts = (jax.lax.broadcast_in_dim(ts_in, acc.shape, (0,)) if ts_in.ndim == 1
          else jnp.broadcast_to(ts_in, acc.shape))
    if bits.nvfp4_fast(jnp.float32):
        return _nvfp4_fast_epilogue(acc, block_max, ts)
    ratio = _divided(_divided(block_max, ts), float(E2M1_MAX))
    nearest = encode_tile(ratio, bits.E4M3).astype(jnp.uint32)
    scale_u32 = bits.scales_rounded_up(nearest, ratio)
    each = bits.scales_decoded(scale_u32)
    pos = each > jnp.float32(0.0)
    safe_each = jnp.where(pos, each, jnp.float32(1.0))
    scaled = jnp.where(pos, _divided(_divided(acc, ts), safe_each), jnp.float32(0.0))
    return encode_tile(scaled, bits.E2M1), scale_u32.astype(jnp.uint8)


def _nvfp4_fast_epilogue(acc: jax.Array, block_max: jax.Array, ts: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`_nvfp4_quantize_epilogue` under the fast forms: `bits.nvfp4_fast_block`'s rule on the tile, its
    block's largest magnitude `block_max` and tensor scale `ts` broadcast over it, by the epilogue's own
    conversions (`encode_tile`) and quotients (`_divided`), so its bytes are `formats.NvFp4Block`'s."""
    codes, positive, inverse = bits.nvfp4_fast_block(
        jax.lax.bitcast_convert_type(block_max, jnp.uint32), _divided(1.0, ts),
        convert=lambda ratio: encode_tile(ratio, bits.E4M3).astype(jnp.uint32), divide=_divided)
    scaled = jnp.where(positive, acc * inverse, jnp.float32(0.0))
    return encode_tile(scaled, bits.E2M1), codes.astype(jnp.uint8)


def _mxfp8_quantize_epilogue(acc: jax.Array) -> tuple[jax.Array, jax.Array]:
    """GEMM epilogue quantizing each 32-column block of fp32 `acc` (`[rows, cols]`, `cols % 32 == 0`) to
    E4M3 codes and OCP MX E8M0 block scales (broadcast over each 32-column block), each its byte (uint8,
    `encode_tile`; viewed as `float8_e4m3fn` and `float8_e8m0fnu` by `gemm_quantized`) via
    `bits.encode_form` inline PTX, bitwise matching `formats.MxFp8.quantized` (rows 8547, 12037)."""
    from dew.nn.kernels.formats import mxfp8_scale_bytes

    # The scale's exponent and E8M0 byte from the block's largest magnitude's bits, as the quantizer takes
    # them (`formats.mxfp8_scale_bytes`; rows 13164, 13249).
    exponent, stored = mxfp8_scale_bytes(_block_max(acc, product_formats.MXFP8.depth))
    # Multiply by the exact normal float32 power 2^-exponent, set in its exponent bits.
    inv_scale = jax.lax.bitcast_convert_type((127 - exponent).astype(jnp.uint32) << jnp.uint32(23),
                                             jnp.float32)
    return encode_tile(acc * inv_scale, bits.E4M3), stored.astype(jnp.uint8)


def quantize_mxfp8_epilogue():
    """GEMM epilogue returning `(e4m3_codes, e8m0_scales)` (each its bytes, uint8) for each 32-column block
    via `bits.encode_form` inline PTX (rows 8547, 12037)."""
    return BlockCodec(_mxfp8_quantize_epilogue, 32)


def blockwise_tile(values: jax.Array, encode: Callable) -> tuple[jax.Array, jax.Array]:
    """Encode one full block per row, retaining the scale as a vector until the consumer stores it.
    Mosaic writes the E4M3 codes as bytes, a block map as native E4M3."""
    from dew.nn.fake_quant import fp8_block_scale

    peak = jnp.max(magnitude_words(values), axis=1)
    scales = fp8_block_scale(jax.lax.bitcast_convert_type(peak, values.dtype))
    inverse = jax.lax.broadcast_in_dim(_reciprocal(scales), values.shape, (0,))
    return encode(values * inverse), scales


def tensor_scaled(acc, rows, weights, matrix_axis=1):
    """Apply the two vectors to the accumulator before rounding. A shared
    weight scale can travel along rows, independent spans follow columns."""
    from dew.nn.precision import twice_scaled

    return twice_scaled(acc, jax.lax.broadcast_in_dim(rows, acc.shape, (0,)),
                        jax.lax.broadcast_in_dim(weights, acc.shape, (matrix_axis,)))


def _scaled_sides(acc, sides, scale_axes):
    n = len(sides) - len(scale_axes)
    first, second, *rest = sides[n:]
    value = tensor_scaled(acc, first, second, scale_axes[1])
    extra = (jax.lax.broadcast_in_dim(v, acc.shape, (0,)) for v in rest)
    return value, (*sides[:n], *extra)


def nvfp4_finish(epilogue, scale_axes: tuple[int, ...]):
    """Scale the accumulator by the operands' tensor scales before applying the consumer. The
    same hook and side axes bind the preview on abstract codes and the executed product."""
    from dew.nn.kernels.templates.gemm import sides as hook_sides
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal, column_local

    finish, tiles = hook_sides.finished(epilogue)

    def scaled(acc, *sides):
        value, operands = _scaled_sides(acc, sides, scale_axes)
        return finish(value, *operands)

    emit = (dataclasses.replace(finish, scale_axes=scale_axes) if isinstance(finish, QuantizedRows)
            else ColumnLocal(scaled, rows_local=isinstance(finish, ColumnLocal) and finish.rows_local)
            if column_local(finish) else scaled)
    shape = hook_sides.LAUNCH_AXES['epilogue']
    axes = (shape,) * len(tiles) + tuple((shape[axis],) for axis in scale_axes)
    return emit, tiles, axes


def _blockwise_fp8_quantized(values: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`values` (`[rows, cols]`, `cols % SCALE_DEPTH == 0`, fp32: the bf16 or fp32 values a recipe quantizes)
    as E4M3 codes a 1 x `SCALE_DEPTH` tile at a time and each tile's power-of-two scale (fp32, broadcast over
    its tile's columns), bitwise `projections.rows_quantized`'s: its scale `fake_quant.fp8_block_scale` of the
    tile's amax, its codes E4M3 of the values over it, the IEEE quotient a product by its exact reciprocal
    (`_reciprocal`, an infinite or NaN block's as the recipe's), by `bits.encode_form` (ties to even,
    saturated), the tile's amax `_block_max`'s (DeepSeek-V3's blockwise FP8 recipe, row 8547)."""
    from dew.nn.fake_quant import fp8_block_scale

    if values.shape[1] == product_formats.SCALE_DEPTH:
        codes, row = blockwise_tile(values, lambda tile: encode_tile(tile, bits.E4M3))
        return codes, jax.lax.broadcast_in_dim(row, values.shape, (0,))
    scale = fp8_block_scale(_block_max(values, product_formats.SCALE_DEPTH))
    return encode_tile(values * _reciprocal(scale), bits.E4M3), scale


def _reciprocal(scale: jax.Array) -> jax.Array:
    """`1 / scale` exactly for `fake_quant.fp8_block_scale`'s scales, so a product by it is the IEEE
    quotient: a normal power of two's its exponent negated (every finite block's: its scale between 2**-22 and
    2**120), +0 for its infinite one (an infinite amax's) and -inf for its -0 (a NaN amax's sentinel)."""
    word = jax.lax.bitcast_convert_type(scale, jnp.uint32)
    biased = (word >> jnp.uint32(23)) & jnp.uint32(0xFF)
    inverse = jax.lax.bitcast_convert_type((jnp.uint32(254) - biased) << jnp.uint32(23), jnp.float32)
    infinite, sentinel = biased == jnp.uint32(0xFF), word == jnp.uint32(0x80000000)
    return jnp.where(infinite, jnp.float32(0.0), jnp.where(sentinel, jnp.float32(-jnp.inf), inverse))


@dataclasses.dataclass(frozen=True)
class QuantizedRows:
    """A GEMM epilogue returning its product rounded to `out_dtype` beside its next product's rows quantized
    as `recipe` quantizes them (`_ROWS_CODECS`): `activation` of its side tiles and the rounded product
    (`activation(*sides, product)`: a gated MLP's rounded gate product its side, row 12689; the product
    itself where none), rounded to `out_dtype`, as the recipe's codes and block scales, bitwise the recipe's
    quantization of that activation, which a separate pass formed from the stored products (row 8547).
    NVFP4's at a given tensor scale, its last side (a delayed-scaling recipe's, each row's the one scale; row
    12721). The recipe-owned block reader and its caller-owned activation are separate: only the latter
    needs restricting from the whole product, a codec reading its format's blocks whole. Column-local
    (`hooks.column_local`) where `activation` is none or declared so: its blocks whole at every read-out a
    launch takes (`pricing.read_out_columns`: tcgen05's 32 or 64 columns, a register accumulator's whole or
    64). `scale_axes`: the axes of the trailing fp32 vectors that scale the sums first
    (`gemm.nvfp4_block_finished`'s tensor scales). `held`, where given, makes the activation's outputs the
    call's own (a fused region's consumer ending in a stated quantize, `fused_gemm.Quantizing`): its first
    `held` returned as they are, its next the rows quantized in their place, any after it as they are, and
    no rounded product among them."""

    activation: Callable | None = None
    out_dtype: Any = jnp.bfloat16
    recipe: str = "blockwise_fp8"
    scale_axes: tuple[int, ...] = ()
    held: int | None = None

    def __post_init__(self):
        if jnp.dtype(self.out_dtype).itemsize > 4:
            raise ValueError(f"a quantizing epilogue reads fp32 at most, not {jnp.dtype(self.out_dtype)}")
        if self.held is not None and self.activation is None:
            raise ValueError("a quantizing epilogue's held outputs are its activation's")

    @property
    def unit(self) -> int:
        return _ROWS_CODECS[self.recipe][1]

    @property
    def tensor_scaled(self) -> bool:
        """Whether its last side is the next rows' tensor scale (NVFP4's)."""
        return self.recipe == "nvfp4"

    def __call__(self, acc, *sides):
        return tuple(self.emitted(acc, lambda: sides))

    def emitted(self, acc, read_sides: Callable[[], tuple]) -> Iterator[jax.Array]:
        """Emit the rounded product before quantizing the activation. A consumer can
        release its stored product registers before encoding a block's codes and scale."""
        sides = ()
        if self.scale_axes:
            acc, sides = _scaled_sides(acc, read_sides(), self.scale_axes)
        rounded = acc.astype(self.out_dtype)
        if self.held is None:
            yield rounded
        if not self.scale_axes:
            sides = read_sides()
        held, scale = (sides[:-1], sides[-1:]) if self.tensor_scaled else (sides, ())
        codec = _ROWS_CODECS[self.recipe][0]
        if self.held is not None and self.activation is not None:
            with _rounding_as_traced():
                outs = self.activation(*held, rounded)
            outs = outs if isinstance(outs, tuple) else (outs,)
            yield from outs[:self.held]
            yield from codec(outs[self.held].astype(jnp.float32), *scale)
            yield from outs[self.held + 1:]
            return
        with _rounding_as_traced():
            hidden = rounded if self.activation is None else self.activation(*held, rounded)
        yield from codec(hidden.astype(self.out_dtype).astype(jnp.float32), *scale)

    def fragment(self, rows, columns, inputs):
        """Specialize the arbitrary activation, not the trusted format's coordinate-respecting codec."""
        from .hooks import column_local
        from .locality import DenseProgram, RowProgram
        if self.activation is None or column_local(self.activation):
            # A declared column-local activation (a gated MLP's SwiGLU) computes any fragment of its own
            # tiles as it is, so the codec stays column-local through its binding (`hooks.column_local`): a
            # tcgen05 launch reads it out a narrower chunk (`pricing.hook_stagings`, the pin's 32 columns).
            return self
        scales = len(self.scale_axes) or int(self.tensor_scaled)
        sides = inputs[1:len(inputs) - scales]
        value = jax.ShapeDtypeStruct((rows, columns), self.out_dtype)
        args = (*sides, value)
        if any(a.shape != value.shape for a in args):
            return None
        act = DenseProgram(RowProgram(self.activation, args, ((0,1),)*len(args), 1))
        return dataclasses.replace(self, activation=act)

    def fits(self, shape):
        from .locality import DenseProgram
        return not shape[1] % self.unit and (not isinstance(self.activation, DenseProgram)
                                             or self.activation.fits(shape))


_ROWS_CODECS: dict[str, tuple[Callable, int]] = {
    "blockwise_fp8": (_blockwise_fp8_quantized, product_formats.SCALE_DEPTH),
    "mxfp8": (_mxfp8_quantize_epilogue, product_formats.MXFP8.depth),
    "nvfp4": (_nvfp4_quantize_epilogue, product_formats.NVFP4.depth)}
"""Each recipe's rows codec (`QuantizedRows`) and the columns its blocks span: DeepSeek-V3's blockwise FP8
(E4M3 codes, fp32 power-of-two scales a 1 x 128 tile, `projections.rows_quantized`'s), MXFP8 (E4M3 codes,
E8M0 scale bytes every 32, `formats.MxFp8.quantized`'s) and NVFP4 (E2M1 codes, E4M3 scale bytes every 16
at a tensor scale, `formats.NvFp4Block.quantized`'s)."""


def rows_forms(recipe: str) -> tuple[Form | None, Form]:
    """How a launch stores a recipe's rows its codec quantizes (`_ROWS_CODECS`, `Hooks.out_forms`): its codes
    a tile, NVFP4's two a byte (`Form.packed`), then its block scales one a row each block of the codec's
    columns, transposed, as the next block-scaled product reads them. The one statement a recipe chain's
    epilogue (`projections`) and a fused quantizing stage (`quantize_stage`) store by."""
    codes = Form(2, packed=True) if recipe == "nvfp4" else None
    return codes, Form(_ROWS_CODECS[recipe][1], transposed=True)


def _rounding_as_traced():
    """In a compiled GPU epilogue, a block whose traced float adds, subtracts and multiplies each round on
    their own, as the traced program rounds them: the no-contract mark
    (`jax.extend.backend.no_contract_attribute`, `set_xla_metadata`, a jitted call's key holding it), under
    which Mosaic GPU lowers them without its `contract` flag, so neither LLVM nor ptxas fuses a product into
    the add that reads it. Its arithmetic otherwise contracts, and gelu's `x + 0.044715 * x ** 3` ran as one
    `fma.rn.bf16x2`, a rounding fewer: an NVFP4 chain's codes left the projections apart's (row 15029: c23's
    28 codes, on an emulated B200). A power's own multiplies (`square`, `integer_pow`) are Mosaic's lowering
    of it, unmarked, its parenthesization its own past a cube; the add reading it rounds on its own all the
    same. Interpreted, or out of a kernel, nothing marked. The epilogue's forward alone, which no derivative
    reads (a chain's is declared, `projections._recipe_chain`)."""
    from jax.experimental.xla_metadata import set_xla_metadata
    from jax.extend.backend import no_contract_attribute

    name = no_contract_attribute("cuda")
    if launches.interpreting() is not False or name is None:
        return contextlib.nullcontext()
    return set_xla_metadata(**{name: True})


class Form(NamedTuple):
    """How a several-output call stores one of its outputs (`Hooks.out_forms`; a tile of its own where None):
    `divisor` of its tile's columns a stored value. Reduced (the default): the value its epilogue broadcast
    across each `divisor`-column block, one a row a block (a next product's block scales, `BlockRows`),
    `transposed` its rows contiguous (`[columns // divisor, rows]`, as a block-scaled product reads them).
    `packed`: two 4-bit codes a byte (`divisor` 2, row-major), the even column's in its low nibble, as a
    sub-byte array packs them (NVFP4's E2M1 codes, `paired`; row 12743). `narrowed`, where nonzero: its
    epilogue computes it a `divisor`-th as wide as the tile (`[rows, columns // divisor]`, row-major) from
    whole runs of `narrowed` columns, `divisor` of them a stored run (a wide gated product's hidden
    activation, one of each gate and up run, `templates.gemm.wide.GROUP`), stored as computed; a tile, and
    every piece its issuer reads out at once, holds whole `unit`s. `summed`: each block's row sum of the
    epilogue's own values (`BlockRows`), fp32 and transposed, `[columns // divisor, rows]`: a row's
    partial sums, whose sum over the blocks (a finishing reduction past the launch) is its sum over the
    product's columns, so no `[rows, columns]` value is stored for a row reduction."""

    divisor: int
    transposed: bool = False
    packed: bool = False
    narrowed: int = 0
    summed: bool = False

    @property
    def unit(self) -> int:
        """The tile columns its epilogue narrows whole (`divisor` runs of `narrowed`), else its `divisor`."""
        return self.divisor * self.narrowed if self.narrowed else self.divisor

    def __repr__(self) -> str:
        # A launch's pick key reads its forms' repr (`grouped_launch._GroupedLaunch.traced`): a form at a
        # later field's default (`narrowed`, `summed`) keys as it did before that field was one.
        later = "".join(f", {name}={getattr(self, name)!r}" for name in ("narrowed", "summed")
                        if getattr(self, name))
        first = f"divisor={self.divisor!r}, transposed={self.transposed!r}, packed={self.packed!r}"
        return f"Form({first}{later})"


class QuantizeStage(NamedTuple):
    """A product's quantizing epilogue stage (`quantize_stage`): its recipe ('mxfp8', 'nvfp4', a
    `QuantizedRows`' own), its block, and its two stored outputs' forms in the stated quantize's order, the
    codes then the scales (`Hooks.out_forms`: NVFP4's codes two a byte, the scales one a row a block stored
    transposed, as a next block-scaled product reads them, transposed back to the quantize's layout after
    the launch); NVFP4's supplied tensor scale, its third output, passes through, a side the stage reads."""

    recipe: str
    block: int
    forms: tuple[Form | None, ...]

    @property
    def scaled(self) -> bool:
        """Whether it reads a supplied tensor scale, a side one a row (`QuantizedRows.tensor_scaled`'s)."""
        return self.recipe == "nvfp4"

    def rows(self, consumer: Callable, held: int, out_dtype) -> QuantizedRows:
        """The epilogue running `consumer(*sides, product)` (the product in `out_dtype`), its outputs the
        call's others (`held` of them) then the values this stage quantizes, and the recipe's codec on those
        values (`QuantizedRows`: bitwise the stated quantize's, its codes then block scales, each a byte
        broadcast across its block, which the stage's `forms` store), at a supplied tensor scale, the last
        side, where it reads one."""
        return QuantizedRows(consumer, out_dtype, self.recipe, held=held)

    def outputs(self, codes: jax.Array, scales: jax.Array, *scale: jax.Array) -> list[jax.Array]:
        """The stated quantize's own outputs (`formats.MxFp8`'s or `NvFp4Block`'s leaves) from what a launch
        stored in its `forms`: the codes' bytes as their float codes, two a byte unpacked, and the scales,
        stored transposed, in the quantize's layout; NVFP4's supplied tensor scale its third."""
        from dew.nn.kernels.formats import MxFp8, NvFp4Block

        if self.recipe == "mxfp8":
            stated = MxFp8(jax.lax.bitcast_convert_type(codes, jnp.float8_e4m3fn),
                           jax.lax.bitcast_convert_type(scales.T, jnp.float8_e8m0fnu))
        else:
            stated = NvFp4Block.packed(codes, jax.lax.bitcast_convert_type(scales.T, jnp.float8_e4m3fn),
                                       *scale)
        return jax.tree.leaves(stated)


def quantize_stage(equation, shape: tuple[int, ...]) -> QuantizeStage | None:
    """The quantizing epilogue stage a stated block-scaled quantize (`derivative_kinds.Quantized`:
    `formats.MxFp8.quantized`, `formats.NvFp4Block.quantized`) is to a product of `shape` (`[rows, columns]`):
    its values the product's shape, its blocks along the product's columns, no live-row bound (a codec reads
    every row), its values unrounded and its scales in rows (a stage stores them so, not in the tiles a
    `tiled` quantize writes), and NVFP4's tensor scale supplied (`QuantizedRows` reads it as a side; a scale
    of the values' own reduces the whole tensor first). None for any other equation: a region's grammar asks
    it of the equation after a product's epilogue (`dew.algebra.fusion`), the region ending there, its outputs
    the stage's."""
    from dew.nn import derivative_kinds

    kind = equation.params.get("kind") if equation.primitive is derivative_kinds.marked_call_p else None
    if (not isinstance(kind, derivative_kinds.Quantized) or kind.transposed or kind.masked
            or kind.rounded is not None or kind.tiled or kind.slices
            or (kind.format == "nvfp4") != kind.scaled):
        return None
    values, *scales = (getattr(var.aval, "shape", None) for var in equation.invars)
    if (values != tuple(shape) or len(shape) != 2 or kind.block != _ROWS_CODECS[kind.format][1]
            or shape[1] % kind.block or scales != [()] * kind.scaled):
        return None
    return QuantizeStage(kind.format, kind.block, rows_forms(kind.format))


def forms_of(out_forms: tuple | None, dtypes: tuple) -> tuple:
    """Each of a call's outputs' form (`Hooks.out_forms`, each a `Form` or its fields' tuple), the outputs'
    `dtypes` its several outputs' (`out_dtypes`): None for a tile of its own; none stated, every output a
    tile. A packed form is two codes a byte, row-major, stored uint8 (its every route's: `_pairs`), the one
    boundary each route's selection reads."""
    if not out_forms:
        return ()
    if len(out_forms) != len(dtypes):
        raise ValueError(f"{len(out_forms)} output forms for {len(dtypes)} outputs")
    forms = _formed(out_forms)
    for form, dtype in zip(forms, dtypes, strict=True):
        if form is not None and form.packed and (form.divisor != 2 or form.transposed
                                                 or jnp.dtype(dtype) != jnp.dtype(jnp.uint8)):
            raise ValueError(f"a packed output is two 4-bit codes a byte, row-major, uint8, not {form} in "
                             f"{jnp.dtype(dtype)}")
        if form is not None and form.narrowed and (form.divisor < 2 or form.transposed or form.packed):
            raise ValueError(f"a narrowed output is a divisor-th of the tile's columns, row-major, not "
                             f"{form}")
        if form is not None and form.summed and (not form.transposed or form.packed or form.narrowed
                                                 or jnp.dtype(dtype) != jnp.dtype(jnp.float32)):
            raise ValueError(f"a summed output is each block's row sums, transposed, fp32, not {form} in "
                             f"{jnp.dtype(dtype)}")
    return forms


def _formed(out_forms) -> tuple:
    """Each of `out_forms` as a `Form` (`_form`), None as it is."""
    return tuple(None if form is None else _form(form) for form in out_forms or ())


def _form(form: Form | tuple) -> Form:
    """`form` as a `Form`, its fields' tuple read in their order."""
    return form if isinstance(form, Form) else Form(*form)


@dataclasses.dataclass(frozen=True)
class BlockRows:
    """A reduced or summed output's chunk written (`stores.Output.write`): `piece`, a consumer's rows by the
    chunk's columns (its staging's, whole blocks: `formed`), into `buffer` (`[blocks, rows]`, transposed:
    `forms_refusal`) as each row's fp32 sum over each block where `summed` (its epilogue's own values), else
    its maximum (each block's value broadcast across its columns by its epilogue: a block scale's), a buffer
    row a block: one row reduction a block over the `sliced`-column slices of the accumulator its columns
    touch (`_blocks_reduced`, `Issuer.sliced_columns`), which Mosaic GPU lowers where a strided read of
    every `divisor`-th column, or a reshape to the blocks and its transpose, does not (on sm90 and sm100). A
    chunk of tcgen05's 64 columns holds four NVFP4 blocks (row 12721), a Hopper one a block."""

    summed: bool
    sliced: int

    def registers(self, share: int, chunk: int, block: int) -> int:
        """The fp32 registers a consumer thread holds past its chunk's values as it writes a `share` of rows
        by `chunk` columns of `block`-column blocks: a block filling no whole slices (`block_spans`) masks
        the slices its columns touch, a tile of their columns formed, where a block of whole slices reads
        its registers as they are."""
        from dew.nn.kernels.templates import resources

        masked = [high - low for start, stop, low, high in block_spans(chunk, block, self.sliced)
                  if (low, high) != (start, stop)]
        return -(-share * max(masked, default=0) // resources.THREADS)

    def __call__(self, buffer, piece: jax.Array) -> None:
        fill, reduce = (jnp.float32(0), jnp.sum) if self.summed else (jnp.float32(-jnp.inf), jnp.max)
        rows = _blocks_reduced(piece.astype(jnp.float32), piece.shape[1] // buffer.shape[0], fill, reduce,
                               self.sliced)
        for block, row in enumerate(rows):  # each block's row stored as it comes
            buffer[block, :] = row.astype(buffer.dtype)


def paired(buffer, piece: jax.Array) -> None:
    """A packed output's chunk written (`stores.Output.write`): `piece`, a consumer's rows by the chunk's
    columns of 4-bit codes, into `buffer` (`[rows, columns / 2]` uint8) two a byte (`_pairs`)."""
    buffer[...] = _pairs(piece)


def _pairs(codes: jax.Array) -> jax.Array:
    """`codes` (`[rows, columns]`, 4-bit codes) two a byte, the even column's in its low nibble, as a
    sub-byte array packs them: in a compiled GPU epilogue's register layout each pair in the thread that
    holds it (`inline_forms.paired`), elsewhere its columns' view as pairs (interpreted, and XLA's form of a
    packed output's store, `stored`), the same bytes."""
    layout = _EPILOGUE_LAYOUT.get() if launches.interpreting() is False else None
    if layout is not None:
        return inline_forms.paired(codes.astype(jnp.uint8), layout)
    rows, columns = codes.shape
    both = codes.astype(jnp.uint8).reshape(rows, columns // 2, 2)
    return both[..., 0] | (both[..., 1] << jnp.uint8(4))


def outputs(part: tuple[int, int], dtypes: tuple, forms: tuple, sliced: int) -> tuple:
    """A consumer's share `part` of each output as its family stages it: `(shape, dtype)` for a tile,
    `stores.Output` for one a form stores (`forms_of`), written by `paired` where packed, else by its blocks'
    rows (`BlockRows`) over the `sliced` columns its family's accumulator slices come in
    (`Issuer.sliced_columns`), which reserve its family's reduction scratch (`stores.Output.reduces`)."""
    from dew.nn.kernels.templates import stores

    if not forms:
        return tuple((part, jnp.dtype(dtype)) for dtype in dtypes)

    def output(dtype, form):
        if form is None:
            return part, jnp.dtype(dtype)
        if form.narrowed:
            return stores.Output(part, jnp.dtype(dtype), divisor=form.divisor, narrowed=True)
        write = paired if form.packed else BlockRows(form.summed, sliced)
        return stores.Output(part, jnp.dtype(dtype), divisor=form.divisor, write=write,
                             transposed=form.transposed, reduces=not form.packed)

    return tuple(output(dtype, form) for dtype, form in zip(dtypes, _formed(forms), strict=True))


def declared(dtype, form: Form | tuple, rows: int, columns: int) -> jax.ShapeDtypeStruct:
    """An output a form stores (`forms_of`) as its call declares it: one value a row each `divisor` of
    `columns`, `[columns // divisor, rows]` where transposed, `[rows, columns // divisor]` otherwise."""
    form = _form(form)
    if columns % form.divisor:
        raise ValueError(f"{columns} columns hold no whole {form.divisor}-column blocks")
    stored_columns = columns // form.divisor
    return jax.ShapeDtypeStruct((stored_columns, rows) if form.transposed else (rows, stored_columns),
                                jnp.dtype(dtype))


def _chunk_unit(out_forms: tuple | None) -> int | None:
    """The columns each staged chunk is whole numbers of where a call's outputs state forms its stores write
    (every such form's `divisor`: a reduced output's blocks, a packed one's pairs), None for none: a narrowed
    one is stored as computed (`forms_refusal` holds its divisor)."""
    divisors = [form.divisor for form in _formed(out_forms) if form is not None and not form.narrowed]
    return math.lcm(*divisors) if divisors else None


def formed(config, out_forms: tuple | None):
    """`config` (a GEMM tile) staging its outputs whole units of its forms' columns at a time where the call
    stores outputs in forms (`Hooks.out_forms`; two buffers, `_block_chunk`'s columns), so each chunk a form's
    `write` takes is whole blocks and pairs (`BlockRows`, `paired`); `config` as it is elsewhere, where it
    states its staging, or where it stages no such chunk. A tensor-memory consumer groups loads
    for a wide block in `staging_chunks` before its hook reads the block."""
    import dataclasses

    from dew.nn.kernels.templates import bundles, stores

    unit = _chunk_unit(out_forms)
    if unit is None or config.staging is not None:
        return config
    family = bundles.named(config.family, jnp.bfloat16, None)
    issued = config.issued(family)
    staging = (_block_chunk(issued, unit, family.specialized(config.share, issued[0]).sliced_columns),
               stores.OUTPUT_BUFFERS)
    if config.chunked_refusal(staging) is not None:
        return config
    return dataclasses.replace(config, staging=staging)


def _block_chunk(issued: tuple[int, int], unit: int, sliced: int) -> int:
    """The columns a chunk of outputs in forms stages, its tile's `issued` columns and pieces
    (`Tiles.issued`): a piece its issuer reads out narrower than the tile, where whole `unit`s (tcgen05's 64
    columns of tensor memory, four NVFP4 blocks), so no piece is sliced in registers; else the least whole
    units a slice of a register accumulator takes whole (`sliced`, `Issuer.sliced_columns`: mma.sync's 32
    columns at two row warps, an 8-column unit four of them; row 12721)."""
    columns, piece = issued
    return piece if piece < columns and piece % unit == 0 else math.lcm(unit, sliced)


def forms_refusal(out_forms: tuple | None, config, *, whole: bool, scattered: bool = False) -> str | None:
    """Why a GEMM launch at `config` stores no output in its form (`Hooks.out_forms`), None where it does or
    the call states none: its staging whole units of the forms' columns a chunk (`formed`, which `BlockRows`
    and `paired` write), each reduced output transposed (`BlockRows` writes a block's maxima or sums as its
    buffer's row, no strided column), its rows landing where they are walked (not `scattered`: a scattered
    output's rows land a row at a time as computed), and a packed row-major output's tiles' shares stored
    `whole` (its store starts at a share's first row, `stores.staged`): a dense call's, or a grouped
    one's whose groups are whole tiles (`row_tiles.whole_tiles`: a vmapped batch's groups of its sequence's
    length), not one whose tile's share starts mid-tile, whose transposed outputs store the share's own rows
    by its threads (`stores.staged`); a narrowed output (`Form.narrowed`) where the tile's family stores one
    (`mosaic.Transport.stores_narrowed`), its stated chunk whole multiples of its divisor."""
    from dew.nn.kernels.templates import bundles

    narrowed = [form for form in _formed(out_forms) if form is not None and form.narrowed]
    if narrowed:
        family = bundles.named(config.family, jnp.bfloat16, None)
        if not family.stores_narrowed:
            return f"a {config.family} launch stores no output narrower than its tile"
        if not whole:
            return ("a narrowed output is a whole-tile call's (a scattered one's rows land a row at a time, "
                    "none narrowed)")
        # Its epilogue narrows whole runs (`Form.unit`): every tile's and every piece its issuer reads out at
        # once (tcgen05's 64 columns), and its stated chunk whole stored columns.
        unit = math.lcm(*(form.unit for form in narrowed))
        if any(each % unit for each in config.issued(family)):
            return (f"a {config.issued(family)} tile's columns and pieces hold no whole {unit}-column runs "
                    "of a narrowed output")
        if config.staging is not None and any(config.staging[0] % form.divisor for form in narrowed):
            return f"a chunk of {config.staging[0]} columns holds no whole column groups of a narrowed output"
    unit = _chunk_unit(out_forms)
    if unit is None:
        return None
    if config.staging is None or config.staging[0] % unit:
        return f"a chunk of outputs in forms is whole {unit}-column units, not {config.staging}"
    if any(form is not None and not (form.packed or form.transposed or form.narrowed)
           for form in _formed(out_forms)):
        return "a launch stores a reduced output transposed, a buffer row a block"
    if scattered:
        return "a scattered output's rows land a row at a time as computed, none in a form"
    if not whole and any(form is not None and not form.transposed for form in _formed(out_forms)):
        return "a packed output is a call's whose tiles store whole shares (dense, or whole-tile groups)"
    return None


def stored(value: jax.Array, form: Form | tuple | None) -> jax.Array:
    """`value` (`[rows, columns]`, an epilogue's output) as its call stores it (`declared`): itself for a
    tile; two codes a byte where `form` packs it (`_pairs`); each block's row sums where summed; else a
    block's first column each block (its value broadcast across its block), `[columns // divisor, rows]`
    where transposed: XLA's form of a form's store."""
    if form is None:
        return value
    form = _form(form)
    if form.narrowed:
        return value
    if form.packed:
        return _pairs(value)
    if form.summed:
        rows, columns = value.shape
        return value.reshape(rows, columns // form.divisor, form.divisor).sum(axis=-1).T
    blocks = value[:, ::form.divisor]
    return blocks.T if form.transposed else blocks


def trimmed(outs: tuple, forms: tuple, rows: int | None, columns: int | None = None) -> tuple:
    """A call's outputs (`declared`'s) to their first `rows` rows and `columns` columns where given, along
    each output's own axes: a transposed output's rows its second axis, its columns its first, a `divisor`th
    of them."""
    def one(out, form):
        if form is None:
            return out[:rows] if columns is None else out[:rows, :columns]
        kept = None if columns is None else -(-columns // form.divisor)
        return out[:kept, :rows] if form.transposed else out[:rows, :kept]

    held = _formed(forms) or (None,) * len(outs)
    return tuple(one(out, form) for out, form in zip(outs, held, strict=True))


def typed_outputs(dtypes: tuple, out_forms: tuple | None, config, *, whole: bool,
                  scattered: bool = False) -> tuple[tuple, tuple]:
    """A `gmm` call's outputs' dtypes and forms (`forms_of`), refused where its tile stores none of them
    (`forms_refusal`): a direct call's as a launch's planning refuses it."""
    typed = tuple(jnp.dtype(dtype) for dtype in dtypes)
    forms = forms_of(out_forms, typed)
    if (refusal := forms_refusal(forms, config, whole=whole, scattered=scattered)) is not None:
        raise ValueError(f"{config}: {refusal}")
    return typed, forms


def output_bytes(dtypes: tuple, out_forms) -> float:
    """`stored_bytes` of a call's outputs' `dtypes` under the forms it names (`forms_of` its `out_forms`)."""
    return stored_bytes(dtypes, forms_of(out_forms, tuple(jnp.dtype(dtype) for dtype in dtypes)))


def stored_bytes(dtypes: tuple, forms: tuple | None) -> float:
    """The bytes a call's outputs store an element of its output: each dtype's over its form's divisor
    (a packed output's two codes a byte, a reduced one's a value a block), none where a form is None."""
    return sum(jnp.dtype(dtype).itemsize / (1 if form is None else form.divisor)
               for dtype, form in zip(dtypes, forms or (None,) * len(dtypes), strict=True))


def on_rows(outs, forms, apply: Callable, *, indices=None):
    """Apply a row permutation to stored results, their cotangents or named residuals.
    A transposed scale or block sum has its logical rows on the last axis."""
    if not forms:
        return jax.tree.map(apply, outs)
    forms = _formed(forms)
    if indices is not None:
        forms = tuple(forms[i] for i in indices)

    def permute(value, form):
        if value is None:
            return None
        if form is not None and form.transposed:
            return apply(value.T).T
        return apply(value)

    return tuple(permute(out, form) for out, form in zip(outs, forms, strict=True))


def stored_all(outs, forms: tuple | None, *, dtypes: tuple | None = None):
    """A call's outputs each as its form stores it (`stored`), the outputs as they are where none states
    one: a several-output call's alone (`forms_of`)."""
    if dtypes is not None:
        outs = tuple(out.astype(dtype) for out, dtype in zip(outs, dtypes, strict=True))
    if not forms:
        return outs
    return tuple(stored(out, form) for out, form in zip(outs, forms, strict=True))


def declared_all(dtypes: tuple, forms: tuple, splits: int, tile, rows: int, columns: int) -> tuple:
    """A `gmm` call's outputs as it declares them where a form reduces one (`declared`), the others its
    tiles (`tile(dtype)`); a call of no depth split's."""
    if splits != 1:
        raise ValueError("an output a form reduces is a call's of no depth split")
    return tuple(tile(dtype) if form is None else declared(dtype, form, rows, columns)
                 for dtype, form in zip(dtypes, forms, strict=True))


def gemm_quantized(lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array | None = None, *,
                   minifloat: bits.Minifloat | type[MxFp8] | type[NvFp4Block] = bits.E4M3,
                   tensor_scale: jax.Array | float | None = None,
                   transpose_rhs: bool = False, precision: PrecisionLike = None,
                   interpret_on_cpu: bool = False) -> tuple[jax.Array, jax.Array] | MxFp8 | NvFp4Block:
    """GEMM whose epilogue quantizes fp32 accumulators directly to FP8 `(codes, scale)` (`bits.E4M3`/
    `bits.E5M2`, dividing by `tensor_scale` on encode so `codes * scale ≈ acc`), block-scaled MXFP8
    (`formats.MxFp8`, bitwise matching `MxFp8.quantized`), or block-scaled NVFP4 (`bits.E2M1` /
    `formats.NvFp4Block`, bitwise matching `NvFp4Block.quantized` at `tensor_scale`; rows 8547, 12037,
    12160)."""
    from dew.nn.kernels.formats import MxFp8, NvFp4Block
    from dew.nn.kernels.gemm import gemm
    from dew.nn.kernels.templates.hooks import Hook, Side

    width = rhs.shape[-2] if transpose_rhs else rhs.shape[-1]
    # Each launch stores its codes and scales as their bytes (`encode_tile`, row 14235), viewed as their
    # float8 dtypes past it: a bitcast, no pass over them.
    if minifloat in (bits.E4M3, bits.E5M2):
        assert isinstance(minifloat, bits.Minifloat)
        ts = jnp.asarray(1.0 if tensor_scale is None else tensor_scale, jnp.float32)
        sides = (() if tensor_scale is None else (Side(jnp.broadcast_to(ts, (lhs.shape[0],)), ('rows',)),))
        out = gemm(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs,
                   epilogue=Hook(BlockCodec(functools.partial(_quantized_epilogue, minifloat), 1), sides),
                   out_dtype=jnp.uint8, precision=precision, interpret_on_cpu=interpret_on_cpu)
        assert isinstance(out, jax.Array)
        return jax.lax.bitcast_convert_type(out, minifloat_dtype(minifloat)), ts
    if minifloat is MxFp8:
        if width % product_formats.MXFP8.depth != 0:
            raise ValueError(f"gemm_quantized(MxFp8) requires width divisible by "
                             f"{product_formats.MXFP8.depth}, got {width}")
        out = gemm(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs,
                   epilogue=Hook(quantize_mxfp8_epilogue()), out_dtype=jnp.uint8,
                   out_dtypes=(jnp.uint8, jnp.uint8), precision=precision, interpret_on_cpu=interpret_on_cpu)
        assert isinstance(out, tuple)
        codes, block_scales = out
        return MxFp8(jax.lax.bitcast_convert_type(codes, jnp.float8_e4m3fn),
                     jax.lax.bitcast_convert_type(block_scales[..., ::32], jnp.float8_e8m0fnu))
    if minifloat == bits.E2M1 or minifloat is NvFp4Block:
        if width % product_formats.NVFP4.depth != 0:
            raise ValueError(
                f"gemm_quantized(NvFp4Block) requires width divisible by {product_formats.NVFP4.depth}, "
                f"got {width}")
        # The one boundary every given scale passes, as `NvFp4Block.quantized`'s does.
        ts = bits.nvfp4_given_scale(1.0 if tensor_scale is None else tensor_scale)
        out = gemm(lhs, rhs, group_sizes, transpose_rhs=transpose_rhs,
                   epilogue=Hook(BlockCodec(_nvfp4_quantize_epilogue, 16),
                                 (Side(jnp.broadcast_to(ts, (lhs.shape[0],)), ('rows',)),)),
                   out_dtype=jnp.uint8, out_dtypes=(jnp.uint8, jnp.uint8),
                   precision=precision, interpret_on_cpu=interpret_on_cpu)
        assert isinstance(out, tuple)
        nibbles, block_scales = out
        return NvFp4Block.encoded(
            nibbles, jax.lax.bitcast_convert_type(block_scales[..., ::16], jnp.float8_e4m3fn), ts)
    raise ValueError(f"gemm_quantized supports E4M3, E5M2, E2M1, MxFp8, or NvFp4Block, got {minifloat}")
