"""GEMM output quantization epilogues (`bits.encode_form`, rows 8547, 12037): inline PTX encoding of fp32
accumulators directly into FP8 (`E4M3`/`E5M2`), block-scaled MXFP8 (`formats.MxFp8`, 32-column E8M0 scales),
or block-scaled NVFP4 (`formats.NvFp4Block`, 16-column E4M3 scales at a supplied `tensor_scale`) using pure
2D register ops that lower across sm80/sm90/sm100/TPU."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
from flax.typing import PrecisionLike

from dew.nn.float_bits import largest_magnitude
from dew.nn.kernels import bits, launches
from dew.nn.kernels.templates import product as product_formats

if TYPE_CHECKING:
    from dew.nn.kernels.formats import MxFp8, NvFp4Block

_MINIFLOAT_DTYPES = {bits.E4M3: jnp.dtype(jnp.float8_e4m3fn), bits.E5M2: jnp.dtype(jnp.float8_e5m2)}


def minifloat_dtype(minifloat: bits.Minifloat) -> jnp.dtype:
    """Storage float8 dtype for `minifloat` (`bits.E4M3` -> `float8_e4m3fn`, `bits.E5M2` -> `float8_e5m2`)."""
    if minifloat not in _MINIFLOAT_DTYPES:
        raise ValueError(f"unsupported FP8 minifloat {minifloat}")
    return _MINIFLOAT_DTYPES[minifloat]


def encode_tile(x: jax.Array, minifloat: bits.Minifloat) -> jax.Array:
    """Each minifloat code in one byte, using the same conversion as the operand codec."""
    words = jax.lax.bitcast_convert_type(x.astype(jnp.float32), jnp.uint32)
    return bits.encode_form(minifloat).traced(words)[0].astype(jnp.uint8)


def _block_max(acc: jax.Array, block: int) -> jax.Array:
    """Broadcast each block's largest magnitude. A hook probed at a partial block reads only its columns."""
    rows, columns = acc.shape
    padded = jnp.pad(acc, ((0, 0), (0, -columns % block))) if columns % block else acc
    peaks = largest_magnitude(padded.reshape(rows, padded.shape[1] // block, block), -1)
    return jnp.repeat(peaks, block, axis=1)[:, :columns]


def _divided(numerator: jax.Array | float, denominator: jax.Array | float) -> jax.Array:
    """Match the scale arithmetic of the operand codec at the rounding boundaries of an encoding."""
    from dew.nn.precision import lowered_divide

    return lowered_divide(jnp.asarray(numerator, jnp.float32), jnp.asarray(denominator, jnp.float32),
                          jnp.int32(0))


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
    `bits.encode_form` and the operand codec's scale arithmetic, bitwise matching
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
    `bits.encode_form`, bitwise matching `formats.MxFp8.quantized`."""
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
    via `bits.encode_form`."""
    return BlockCodec(_mxfp8_quantize_epilogue, 32)


def blockwise_tile(values: jax.Array, encode: Callable) -> tuple[jax.Array, jax.Array]:
    """Encode one full block per row, retaining the scale as a vector until the consumer stores it.
    Mosaic writes the E4M3 codes as bytes, a block map as native E4M3."""
    from dew.nn.fake_quant import fp8_block_scale

    scales = fp8_block_scale(largest_magnitude(values, axis=1))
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
        # A held decision's key reads its forms' repr: a form at a later field's default (`narrowed`,
        # `summed`) keys as it did before that field was one.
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
    of the values' own reduces the whole tensor first). None for any other equation: a fused product asks
    it of the equation after its epilogue (`fused_gemm`), the region ending there, its outputs the stage's."""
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


def _pairs(codes: jax.Array) -> jax.Array:
    """Pack two four-bit codes per byte, the even column in the low nibble."""
    rows, columns = codes.shape
    both = codes.astype(jnp.uint8).reshape(rows, columns // 2, 2)
    return both[..., 0] | (both[..., 1] << jnp.uint8(4))


def stored(value: jax.Array, form: Form | tuple | None) -> jax.Array:
    """`value` (`[rows, columns]`, an epilogue's output) as its call stores it: itself for a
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
