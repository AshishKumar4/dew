"""Low-precision formats at their bits (docs/design/algebra.md §7): each code's decode and encode in integer
arithmetic, exact on every word by its tests, and NVFP4's block and tensor scales."""

from __future__ import annotations

import functools
import operator
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.division import correctly_rounded_divide
from dew.nn.fake_quant import E2M1_MAX, E4M3_MAX, e2m1_quotient, fp8_codes, largest_peak
from dew.nn.float_bits import narrowed_float32, quiet_nan, raised_exactly, raw_fields, widened_exactly
from dew.nn.kernels.product import NVFP4


def scales_decoded(codes: jax.Array) -> jax.Array:
    """Block scales' E4M3 codes (uint8 or uint32, a code each) as float32, exactly: a code's fields moved
    where float32's lie, its value times 2^-120, and the one restore rule (`float_bits.raised_exactly`, the
    owed 2^120 from its bits: a subnormal scale as its mantissa's integer times 2^-9, never through a
    flushing lane). E4M3's two NaN codes, 0x7F and 0xFF, retain their sign with a quiet NaN payload, as the
    cast does. The fields alone would read them as 480 and -480 (row 3580)."""
    word = jnp.uint32
    held = codes.astype(word)
    pattern = ((held << word(20)) ^ ((held >> word(3)) << word(27))) & word(0x87F00000)
    value = raised_exactly(jax.lax.bitcast_convert_type(pattern, jnp.float32), jnp.int32(120))
    return jnp.where(held & 0x7F == 0x7F, quiet_nan((held & np.uint32(0x80)) != 0, jnp.float32), value)


def e8m0_decoded(codes: jax.Array) -> jax.Array:
    """Decode E8M0 scale bytes (`uint8` or `uint32`, the bits past a byte unread) to float32: normal powers
    `2^(e-127)` for `1..254`, subnormal `2^-127` for `0x00`, and NaN for `0xFF` (row 9040), the last two
    their exponent field beside the significand's first bit, with no branch."""
    word = jnp.uint32
    exponent = codes.astype(word) & word(0xFF)
    between = jnp.minimum((exponent + word(1)) & word(0xFE), word(1))  # 1 for 1..254, 0 for the endpoints
    pattern = exponent << word(23) | (word(0x00400000) & ~(between << word(22)))
    return jax.lax.bitcast_convert_type(pattern, jnp.float32)


NVFP4_OWED = 2.0 ** 8
"""The factor an NVFP4 matrix's decode (`formats.NvFp4.stage_values`) owes its values, which the epilogue's
fp32 scale takes: each code times its block scale over 2^8 is exact in bfloat16 and within its range."""


class Minifloat(NamedTuple):
    """A narrow float an encode rounds fp32 to (`encoded`): its exponent and mantissa bits, its bias, its
    largest finite code (the saturated one) and the code a NaN takes (None where it has none: e2m1, whose
    NaN saturates as the largest's)."""

    exponent: int
    mantissa: int
    bias: int
    largest: int
    nan: int | None

    @property
    def width(self) -> int:
        return 1 + self.exponent + self.mantissa

    @property
    def codes_per_word(self) -> int:
        """The codes a uint32 word holds (`packed`'s grouping, `fake_quant`'s held E4M3 codes')."""
        return 32 // self.width

    @property
    def largest_float32(self) -> int:
        """The largest finite code's value as fp32 bits: what a value past it saturates to."""
        exponent, fraction = self.largest >> self.mantissa, self.largest & ((1 << self.mantissa) - 1)
        return (exponent - self.bias + 127) << 23 | fraction << (23 - self.mantissa)


E4M3 = Minifloat(exponent=4, mantissa=3, bias=7, largest=0x7E, nan=0x7F)
"""FP8 e4m3fn: no infinity, its largest finite 448 (0x7E), NaN 0x7F."""

E5M2 = Minifloat(exponent=5, mantissa=2, bias=15, largest=0x7B, nan=0x7F)
"""FP8 e5m2: its largest finite 57344 (0x7B), NaN 0x7F as the saturating cvt keeps it."""

E2M1 = Minifloat(exponent=2, mantissa=1, bias=1, largest=0x7, nan=None)
"""FP4 e2m1 (NVFP4's code): its largest 6 (0x7), no NaN."""


def decoded(codes: jax.Array, minifloat: Minifloat, dtype: jax.typing.DTypeLike = jnp.float32) -> jax.Array:
    """`minifloat` codes (uint32 a code) in `dtype`, fp32 or wider, exactly, by integer arithmetic: a normal
    code's exponent (rebiased to fp32's) and mantissa moved into an fp32 pattern, a subnormal code's mantissa
    times its place (2^(1 - bias - mantissa bits)), its sign kept, and non-finite codes mapped to +-inf or NaN
    from the format's own `nan`/`largest` fields (bitwise XLA's cast on every code, row 8549). No conversion
    instruction, which an older family lacks (an A100's ptxas refused the FP8 cvt, sm89's
    `cvt ... .e4m3x2`)."""
    word = jnp.uint32
    exponent = (codes >> word(minifloat.mantissa)) & word((1 << minifloat.exponent) - 1)
    mantissa = codes & word((1 << minifloat.mantissa) - 1)
    sign = (codes >> word(minifloat.exponent + minifloat.mantissa)) << word(31)
    raised = (exponent + word(127 - minifloat.bias)) << word(23)
    normal = jax.lax.bitcast_convert_type(sign | raised | (mantissa << word(23 - minifloat.mantissa)),
                                          jnp.float32).astype(dtype)
    subnormal = mantissa.astype(dtype) * jnp.asarray(2.0 ** (1 - minifloat.bias - minifloat.mantissa), dtype)
    value = jnp.where(exponent == 0, jnp.where(sign != 0, -subnormal, subnormal), normal)
    if minifloat.nan is not None:
        magnitude = codes & word((1 << (minifloat.width - 1)) - 1)
        inf_code = ((1 << minifloat.exponent) - 1) << minifloat.mantissa
        if inf_code > minifloat.largest:
            inf = jax.lax.bitcast_convert_type(sign | word(0x7F800000), jnp.float32)
            value = jnp.where(magnitude == word(inf_code), inf.astype(dtype), value)
        nan = magnitude > word(max(minifloat.largest, inf_code))
        value = jnp.where(nan, quiet_nan(sign != 0, jnp.float32).astype(dtype), value)
    return value


def encoded[Words: (np.ndarray, jax.Array)](x: Words, minifloat: Minifloat, xp=jnp) -> Words:
    """fp32 `x` (as uint32 bits) rounded to `minifloat`'s codes, uint32 a code: to nearest, ties to even,
    saturating finite (an infinity, or a value past the largest, as the largest), a NaN as its NaN code
    (the largest's where it has none), as `cvt.rn.satfinite` gives it where a family has the instruction.
    Integer arithmetic alone (a family without the cvt, sm80's and sm86's, issues it so): the magnitude
    clipped to the largest as an unsigned minimum, then one rounding shift of the fp32 exponent and fraction
    for a normal result, of the significand with its implicit bit past the subnormal's place otherwise, its
    carry into the exponent the rounding's own."""
    word = xp.uint32
    sign = x >> word(31)
    magnitude = xp.minimum(x & word(0x7FFFFFFF), word(minifloat.largest_float32))
    nan = (x & word(0x7FFFFFFF)) > word(0x7F800000)
    biased = (magnitude >> word(23)).astype(xp.int32)
    exponent = biased - (127 - minifloat.bias)
    fraction = magnitude & word(0x7FFFFF)
    normal = exponent >= 1
    significand = xp.where(normal, word(0), (biased != 0).astype(word) << word(23)) | fraction
    value = xp.where(normal, exponent.astype(word) << word(23) | fraction, significand)
    beyond = xp.minimum(23 - minifloat.mantissa + 1 - exponent, 31)
    shift = xp.where(normal, 23 - minifloat.mantissa, beyond).astype(word)
    half = (word(1) << (shift - word(1))) - word(1)
    code = (value + half + (value >> shift & word(1))) >> shift
    nan_code = minifloat.largest if minifloat.nan is None else minifloat.nan
    code = xp.where(nan, word(nan_code), code)
    return code | sign << word(minifloat.width - 1)


def packed[Words: (np.ndarray, jax.Array)](codes: Words, minifloat: Minifloat, *,
                                           word: jax.typing.DTypeLike = np.uint32) -> Words:
    """`codes` (unsigned, a code each, `[..., n]`) packed into unsigned `word`s (uint32 by default) along the
    last axis, `[..., n * width / bits]`: e4m3's and e5m2's four a uint32 little-endian (code 0 in the low
    byte, as `cvt ...x2` pairs and a bf16-ordered store give them), e2m1's eight in OCP's natural order (code
    `i` at bits `4 i`), as `formats.NvFp4` holds them, or two a byte (uint8: the even code in the low nibble,
    NVFP4's stored bytes). Each word its codes' shifts and ors, unrolled over its places: an elementwise
    fusion forms whole words a thread (row 14171), the one packing of codes into words (`fake_quant`'s held
    E4M3 codes too; `unpacked`'s inverse)."""
    word = np.dtype(word)
    per = 8 * word.itemsize // minifloat.width
    # Its words counted, not inferred: an empty leading axis infers none.
    grouped = codes.reshape(*codes.shape[:-1], codes.shape[-1] // per, per)
    return functools.reduce(operator.or_, (grouped[..., place].astype(word)
                                           << word.type(minifloat.width * place) for place in range(per)))


def unpacked(words: jax.Array, minifloat: Minifloat) -> jax.Array:
    """The codes unsigned `words` (`[..., n]`) hold in `packed`'s order, a uint32's or a byte's (4-bit codes
    two a byte), uint32 along the last axis: each read where its word lies, by shifts that are no constant
    array, which a composite would take as an operand of its own."""
    per, width = 8 * words.dtype.itemsize // minifloat.width, jnp.uint32(minifloat.width)
    shifts = jax.lax.broadcasted_iota(jnp.uint32, (*words.shape, per), words.ndim) * width
    codes = (words.astype(jnp.uint32)[..., None] >> shifts) & jnp.uint32((1 << minifloat.width) - 1)
    return codes.reshape(*words.shape[:-1], per * words.shape[-1])


def nvfp4_tensor_scale(largest: jax.Array, quotient=None) -> jax.Array:
    """NVFP4's tensor scale of a tensor whose largest magnitude is `largest` (`nvfp4_coded`'s rule): it over
    6 * 448, at least fp32's least normal, 1 where it is zero, the quotient correctly rounded under every
    forms (`correctly_rounded_divide`: one scalar's division, free, and the reference's IEEE scale, which a
    backend's division by a constant, XLA's product with its rounded reciprocal, misses by an ulp) or
    `quotient`'s (a float64 truth's, `nvfp4_quotient`). A delayed-scaling recipe's scale of the largest
    magnitude its amax history holds (`dew.nn.dense.delayed_tensor_scale`, row 12721)."""
    quotient = correctly_rounded_divide if quotient is None else quotient
    least_normal = np.float32(np.finfo(np.float32).tiny)
    over = quotient(largest, np.float32(E2M1_MAX * E4M3_MAX))
    held, _, _, _ = raw_fields(largest)
    positive = (held != 0) & (held <= np.asarray(np.inf, largest.dtype).view(held.dtype))
    return jnp.where(positive, jnp.maximum(over, least_normal), np.float32(1))


def nvfp4_given_scale(tensor) -> jax.Array:
    """A tensor scale given in place of a tensor's own (a delayed-scaling recipe's, row 12721) as fp32: the
    one boundary every given scale passes (`nvfp4_coded`'s, an operand's stored one, a product epilogue's),
    refused unless one scalar, so no array of them quantizes each row at its own and scales each column by
    another's."""
    if jnp.ndim(tensor) != 0:
        raise ValueError(f"an NVFP4 tensor scale is one scalar, not a {jnp.shape(tensor)} array")
    return jnp.asarray(tensor, jnp.float32)


def nvfp4_own_scale(values: jax.Array, axes: tuple[str, ...] = ()) -> jax.Array:
    """`values`' own NVFP4 tensor scale, current scaling's: their largest peak's (`largest_peak`, a NaN
    masked, an infinity kept), correctly rounded at fp32 (`nvfp4_tensor_scale`'s), a float64 truth's at its
    own width. Inside a map splitting a tensor's rows over the manual `axes`, each device's `values` its
    share, the whole tensor's: the peak taken over every share (`jax.lax.pmax`). The one rule a quantization
    of them (`nvfp4_blocks`, `nvfp4_quantize`) and a recipe's map (`dew.nn.kernels.projections`) read."""
    wider = nvfp4_quotient(values.dtype) if values.dtype == jnp.float64 else None
    peak = largest_peak(None, values)
    return nvfp4_tensor_scale(jax.lax.pmax(peak, axes) if axes else peak, wider)


def nvfp4_quotient(dtype):
    """NVFP4's division of values of `dtype` to fp32, the one its XLA rule and its launch take
    (`dew.nn.kernels.nvfp4_quantize`): the backend's own `/` under the run's fast forms, as JAX's and
    Transformer Engine's quantizers divide; IEEE division's under the accurate forms
    (`precision.correctly_rounded_divide`, a launch's `div.rn.f32`), so the codes are the reference
    quantizer's bytes, a code whose quotient lies on an E2M1 midpoint among them; at a float64 truth's width,
    the float32 values' float64 quotient rounded once to fp32, each operand widened and the quotient narrowed
    on their bits (`widened_exactly`, `narrowed_float32`: a subnormal kept, which a flushing convert drops;
    row 14083), the same value (a quotient of 24-bit operands rounded to 53 bits, then to 24, rounds as
    once: 53 >= 2 x 24 + 2)."""
    from dew.nn.kernels.generation import numerics

    if dtype == jnp.float32:
        return correctly_rounded_divide if numerics().accurate else jnp.divide

    def quotient(numerator, denominator):
        # The float32 operand widened from its bits, which a flushing convert would zero (a subnormal scale).
        return narrowed_float32(jnp.asarray(numerator, dtype) / widened_exactly(denominator, dtype))
    return quotient


def nvfp4_coded(x: jax.Array, tensor: jax.Array | None = None) -> tuple[jax.Array, jax.Array, jax.Array]:
    """NVFP4 codes for a [depth, columns] matrix, its block scales and its tensor scale, resolving Explicit
    `unreduced` partial sums before scaling (row 18766)."""
    from dew.nn.sharding import sums_taken

    x = sums_taken(x)
    blocks = x.reshape(-1, NVFP4.depth, x.shape[-1])
    codes, scales, tensor = nvfp4_blocks(blocks, 1, tensor, encoded=True)
    return codes.reshape(x.shape), scales, tensor


def nvfp4_slices(blocks, tensor, slices: tuple[int, ...], *, encode: Callable, restore: Callable):
    """Encode each requested residual once, sharing the original tensor scale.
    The two storage layouts supply their code and scale representation. A
    repeated term reuses its bytes at each requested contraction position."""
    codes, scales, tensor = encode(blocks, tensor)
    terms = [(codes, scales)]
    for _ in range(max(slices, default=0)):
        value = restore(codes, scales)
        # The decoded block's six significant bits multiply either half
        # exactly, so contracting a multiply-add cannot change the next code.
        if blocks.dtype == jnp.float64:
            blocks = blocks - value * tensor
        else:
            word = jax.lax.bitcast_convert_type(tensor, jnp.uint32)
            shift = jnp.uint32((jnp.finfo(jnp.float32).nmant + 1) // 2)
            high = jax.lax.bitcast_convert_type((word >> shift) << shift, jnp.float32)
            blocks = (blocks - value * high) - value * (tensor - high)
        codes, scales, _ = encode(blocks, tensor)
        terms.append((codes, scales))
    return tuple(terms[i] for i in slices or (0,)), tensor


def nvfp4_blocks(blocks: jax.Array, axis: int, tensor: jax.Array | None, *, encoded: bool = False,
                 over: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
                 candidate: Callable[[jax.Array], jax.Array] | None = None):
    """Quantize each group of sixteen along `axis`, in source layout. The tensor scale
    divides once, rounded to fp32. Its block's scale is the least E4M3 value at or
    above that block's largest quotient over six. A supplied scale may saturate both.
    Two hooks a kernel tracing the rule supplies (a Pallas Triton launch's, which lowers
    no platform branch or barrier), None today's arithmetic: `over(blocks, tensor)`, the
    per-element quotient alone, the caller's division. The bytes are the rule's exactly
    only under IEEE fp32 division rounded to nearest with subnormals kept; a faster one
    (`div.full`) may move a code whose quotient lies within its error of an E2M1
    midpoint, and a block's scale by one E4M3 step where its peak lies within it of six
    times an E4M3 value; `candidate(x)`, the E4M3FN code of
    `x` that `fake_quant.fp8_codes`' CUDA arm gives (float8_e4m3fn), clipped to +-448 then
    rounded to nearest even. `_scale_ceiling` corrects a candidate one step low alone; a NaN never
    reaches it (the peak masks it), and an infinite peak clips to 448, never to NaN. Under the run's fast
    forms an fp32 block's codes and scales are Transformer Engine's instead (`nvfp4_fast`,
    `nvfp4_fast_scaled`), their codes `encoded`'s rounding of the scaled values."""
    quotient = nvfp4_quotient(blocks.dtype)
    tensor = nvfp4_own_scale(blocks) if tensor is None else nvfp4_given_scale(tensor)
    if nvfp4_fast(blocks.dtype):
        values, scales = nvfp4_fast_scaled(blocks, axis, nvfp4_encode_scale(tensor), candidate=candidate)
        codes = e2m1_codes(values)
        return (codes if encoded else decoded(codes, E2M1)), scales, tensor
    quotients = quotient(blocks, tensor) if over is None else over(blocks, tensor)
    # Keep subnormal maxima on flushing backends. A finite value yielding NaN does
    # not set a block peak (zero over zero beside a nonzero value, for example).
    word = jnp.uint32
    infinity = word(0x7F800000)
    magnitude = jax.lax.bitcast_convert_type(quotients, word) & word(0x7FFFFFFF)
    peak = jnp.max(jnp.where((magnitude > infinity) & jnp.isfinite(blocks), word(0), magnitude), axis=axis)
    # A negative or NaN tensor scale, or an all-zero block at scale zero, gets
    # a NaN block scale. Keep 0/0's positive NaN for the code of a mixed block.
    scale = jax.lax.bitcast_convert_type(tensor, word)
    invalid = (scale > infinity) | ((peak == 0) & (scale == 0))
    # Multiplication by RN(1/6) gives either neighbour on the much coarser E4M3
    # grid. Compare back in the numerator's units: six times an E4M3 value is
    # exact, and a step above it divides to at least 2/3 ulp above the boundary.
    # At zero, the first three subnormal words divided by six round to zero.
    largest = jax.lax.bitcast_convert_type(peak, jnp.float32)
    ratio = largest * np.float32(1 / E2M1_MAX)
    code = fp8_codes(ratio, stored=True) if candidate is None else candidate(ratio)
    limit = jax.lax.bitcast_convert_type(code.astype(jnp.float32) * E2M1_MAX, word)
    nearest = jax.lax.bitcast_convert_type(code, jnp.uint8).astype(word)
    rounded = _scale_ceiling(nearest, jnp.maximum(limit, word(3)), peak)
    stored = jnp.where(invalid, word(E4M3.nan), rounded).astype(jnp.uint8)
    scales = jax.lax.bitcast_convert_type(stored, jnp.float8_e4m3fn)
    each = jnp.expand_dims(scales.astype(jnp.float32), axis)
    positive = each > 0
    values = jnp.where(positive, jnp.where(magnitude > infinity, jnp.inf, quotients), 0)
    codes = e2m1_quotient(values, jnp.where(positive, each, 1), encoded=encoded)
    return codes, scales, tensor


def nvfp4_fast(dtype) -> bool:
    """Whether NVFP4's rule quantizes values of `dtype` as Transformer Engine's quantizer does
    (`nvfp4_fast_scaled`): fp32 ones under the run's fast forms (`generation.numerics`, the default), which
    pay no speed for accuracy past that reference's (BIBLE 6); the accurate forms', and a float64 truth's,
    the least E4M3 scale and the exact quotient's E2M1 rounding (`nvfp4_blocks`). JAX keys its traces on the
    run's numerics (`_cache.NUMERICS`), so no program traced under one forms is another's."""
    from dew.nn.kernels.generation import numerics

    return jnp.dtype(dtype) == jnp.float32 and not numerics().accurate


NVFP4_ROW_SPAN = 1536.0
"""The steps of a row's own scale its largest magnitude spans (`nvfp4_rows_coded`): six, E2M1's largest value,
times a block scale of 256, so a row's largest block takes a scale E4M3 holds with room above it."""


def nvfp4_rows_coded(rows: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`rows` `[..., depth]`, fp32 or wider, in NVFP4, each row at a scale of its own: the codes (uint32 a
    code) and the E4M3 scale of each sixteen `[..., depth / 16]`, decided in fp32, and the rows' scales
    `[...]` in their own dtype, whose product with a code's value and its block's scale is the rounded value.
    As vLLM rounds a quantized expert's inputs (`models/inkling2/nvidia/ops/nvfp4.py` `_quantize_block` at
    627372b04): a row's scale is its largest magnitude over `NVFP4_ROW_SPAN`; each sixteen are coded twice,
    their largest taken to six and to four, and keep the second where its absolute error sums to less. A row
    of zeros has a scale of zero."""
    largest = np.float32(np.finfo(np.float32).max)
    peak = jnp.max(jnp.abs(rows), axis=-1, keepdims=True)
    scaled = peak * np.float32(1 / NVFP4_ROW_SPAN)
    rows, peak, outer = (each.astype(jnp.float32) for each in (rows, peak, scaled))
    encode = jnp.minimum(correctly_rounded_divide(np.float32(NVFP4_ROW_SPAN), peak), largest)
    decode = correctly_rounded_divide(np.float32(1), encode)
    blocks = rows.reshape(*rows.shape[:-1], -1, NVFP4.depth)
    tallest = jnp.max(jnp.abs(blocks), axis=-1)

    def taken_to(value: float) -> tuple[jax.Array, jax.Array, jax.Array]:
        ratio = jnp.minimum(tallest * (encode * np.float32(1 / value)), np.float32(E4M3_MAX))
        stored = fp8_codes(ratio, stored=True)
        scale = stored.astype(jnp.float32)
        inverse = jnp.minimum(correctly_rounded_divide(np.float32(1), scale * decode), largest)
        codes = e2m1_codes(blocks * inverse[..., None])
        restored = decoded(codes, E2M1) * scale[..., None] * outer[..., None]
        return codes, jax.lax.bitcast_convert_type(stored, jnp.uint8), jnp.sum(
            jnp.abs(restored - blocks), axis=-1)

    (codes, scales, error), (lower, lower_scales, lower_error) = taken_to(E2M1_MAX), taken_to(4.0)
    kept = lower_error < error
    codes = jnp.where(kept[..., None], lower, codes).reshape(rows.shape)
    scales = jax.lax.bitcast_convert_type(jnp.where(kept, lower_scales, scales), jnp.float8_e4m3fn)
    return codes, scales, scaled[..., 0]


def nvfp4_encode_scale(tensor: jax.Array) -> jax.Array:
    """NVFP4's encode scale at the fp32 `tensor` scale (Transformer Engine's `S_enc`, `nvfp4_fast_scaled`'s):
    its IEEE reciprocal, which a launch's caller takes in XLA and hands its program (`nvfp4_quantize`)."""
    return correctly_rounded_divide(np.float32(1), tensor)


def nvfp4_fast_scaled(blocks: jax.Array, axis: int, encode: jax.Array,
                      candidate: Callable[[jax.Array], jax.Array] | None = None
                      ) -> tuple[jax.Array, jax.Array]:
    """Transformer Engine's NVFP4 quantization of fp32 `blocks` (each sixteen along `axis`) at the `encode`
    scale (`nvfp4_encode_scale`), short of its codes' rounding: the values its E2M1 conversion rounds
    (`e2m1_codes`; PTX's `cvt.rn.satfinite.e2m1x2.f32` in a launch) and each block's E4M3 scale, by
    `nvfp4_fast_block`'s arithmetic on each block's largest magnitude (by its words: a NaN's past every finite
    one), its E4M3 conversion `candidate` (as `nvfp4_blocks`', or `fake_quant.fp8_codes`). A block of no
    positive scale holds zeros."""
    word = jnp.uint32
    magnitude = jax.lax.bitcast_convert_type(blocks, word) & word(0x7FFFFFFF)

    def converted(ratio):
        code = fp8_codes(ratio, stored=True) if candidate is None else candidate(ratio)
        return jax.lax.bitcast_convert_type(code, jnp.uint8).astype(word)

    codes, positive, inverse = nvfp4_fast_block(jnp.max(magnitude, axis=axis), encode, convert=converted,
                                                decode=_e4m3_values)
    positive, inverse = (jnp.expand_dims(each, axis) for each in (positive, inverse))
    values = jnp.where(positive, blocks * inverse, np.float32(0))
    return values, jax.lax.bitcast_convert_type(codes.astype(jnp.uint8), jnp.float8_e4m3fn)


def nvfp4_fast_block(peak: jax.Array, encode: jax.Array, *, convert: Callable[[jax.Array], jax.Array],
                     decode: Callable[[jax.Array], jax.Array] = scales_decoded,
                     divide: Callable[[jax.Array, jax.Array], jax.Array] = correctly_rounded_divide
                     ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Transformer Engine's NVFP4 arithmetic for a block of largest magnitude `peak` (its word, uint32) at
    the `encode` scale (`nvfp4_encode_scale`): its E4M3 scale's code (uint32), whether that scale is
    positive, and the multiplier its values take; the one rule `nvfp4_fast_scaled` and a GEMM epilogue's
    quantize take (`quantized._nvfp4_quantize_epilogue`), each with its backend's own operations, every one
    correctly rounded, so their bytes are one another's: `convert(ratio)`, the E4M3 code of an fp32 ratio
    rounded to nearest, saturating at 448; `decode(code)`, the code's value; `divide`, IEEE division. The
    encode scale is held at fp32's largest finite value (a subnormal or zero tensor scale's), so a block's
    zeros stay zeros; its scale is its peak times that over six; its multiplier that over its scale. A NaN
    peak, a NaN or negative tensor scale, or a zero peak at an encode scale past fp32's, takes a NaN scale
    (`nvfp4_blocks`'), whatever `convert` makes of the ratio."""
    word = jnp.uint32
    infinity = word(0x7F800000)
    stated = jax.lax.bitcast_convert_type(encode, word)
    invalid = (stated > infinity) | (peak > infinity) | ((peak == 0) & (stated == infinity))
    held = jnp.minimum(encode, np.float32(np.finfo(np.float32).max))
    ratio = jax.lax.bitcast_convert_type(peak, jnp.float32) * (held * np.float32(1 / E2M1_MAX))
    codes = jnp.where(invalid, word(E4M3.nan), convert(ratio))
    each = decode(codes)
    positive = each > 0
    return codes, positive, divide(held, jnp.where(positive, each, np.float32(1)))


def _e4m3_values(codes: jax.Array) -> jax.Array:
    """E4M3 `codes` (uint32 a code) as fp32, by the cast."""
    return jax.lax.bitcast_convert_type(codes.astype(jnp.uint8), jnp.float8_e4m3fn).astype(jnp.float32)


def e2m1_codes(values: jax.Array) -> jax.Array:
    """fp32 `values`' E2M1 codes (uint32 a code, its sign bit 3): rounded to nearest, ties to even, saturating
    finite at 6, as PTX's `cvt.rn.satfinite.e2m1x2.f32` gives them a pair (`encoded`'s integer rounding)."""
    return encoded(jax.lax.bitcast_convert_type(values, jnp.uint32), E2M1)


def scales_rounded_up(nearest: jax.Array, ratio: jax.Array) -> jax.Array:
    """The least E4M3 code covering a kernel's already rounded fp32 ratio."""
    return _scale_ceiling(nearest, jax.lax.bitcast_convert_type(scales_decoded(nearest), jnp.uint32),
                          jax.lax.bitcast_convert_type(ratio, jnp.uint32))


def _scale_ceiling(nearest, limit, target):
    """Step up by unsigned magnitude, preserving subnormal targets and saturating at 448."""
    word = jnp.uint32
    rounded = jnp.where(limit < target, jnp.minimum(nearest + word(1), word(E4M3.largest)), nearest)
    return jnp.where(target > word(0x7F800000), word(E4M3.nan), rounded)
