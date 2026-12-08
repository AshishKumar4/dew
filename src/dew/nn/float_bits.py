"""A float's bits, read and set: its raw fields (`raw_fields`), its sign, exponent and significand
(`float_bits`, `binade_of`), a power of two set in its exponent bits (`exact_power2`), fp32 scaled by a power
of two from its bits (`raised_exactly`, `lowered_rounded`) and a float widened exactly (`widened_exactly`),
so a process whose float multiply or conversion flushes a subnormal (XLA's CPU) still reads, scales and
widens one. Integer arithmetic on a float's bits alone, which `dew.nn.precision`'s arithmetic (`power2`,
`aligned_sum`, `float64_sum`) and the kernel templates read."""

from __future__ import annotations

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.typing import DTypeLike

from dew.nn.nested import nested


@functools.partial(nested, static_argnames=('dtype',))
def exact_power2(n: jax.typing.ArrayLike, dtype: DTypeLike = jnp.float32) -> jax.Array:
    """`2^n` in `dtype`, exactly, for an integral `n` within its normal exponents, set in its exponent bits at
    the format's own bias (its encoding of 1.0's), and +0 at `minexp - 1` in a format whose biased exponent 0
    holds its zero (IEEE's binary formats, bfloat16, the float8s); E8M0, whose every biased exponent below its
    NaN's is a power and none a zero, from `minexp` to `maxexp - 1`: the one owner of an exact power of two.
    No `exp2`, which XLA computes as `exp(n ln 2)` and whose products it fuses into one `exp` of their sum. A
    format whose width no integer holds (FP6) takes float32's power, its sentinel its own zero, cast to it,
    exactly. `dtype` is the one JAX makes of it (a Python `float` float32 where x64 is off). Past `maxexp - 1`
    `n` is set in the field as the word's two's complement holds it, which a quantizer's ceiling reads
    (`fake_quant`): IEEE's infinity at `maxexp`, and in float32 a NaN's `maxexp + 1` the sign bit alone,
    `0x80000000`."""
    dtype = jax.dtypes.canonicalize_dtype(dtype)
    limits = jnp.finfo(dtype)
    # Its value, not a narrow type's wrap of a sentinel (an unsigned 2-bit -3 is 1).
    n = jnp.asarray(n).astype(jnp.int32)
    if not hasattr(jnp, f"int{limits.bits}"):
        power = jnp.where(n == limits.minexp - 1, np.float32(0), exact_power2(n, jnp.float32))
        return power.astype(dtype)
    word = jnp.dtype(f"int{limits.bits}")
    bias = int(np.asarray(1.0, dtype).view(f"uint{limits.bits}")) >> limits.nmant
    # Two's complement at the word's width: E8M0's biased exponents past 127 wrap negative, their bits kept.
    biased = n.astype(word) + word.type(bias)
    bits = jax.lax.shift_left(biased, jnp.full_like(biased, limits.nmant))
    return jax.lax.bitcast_convert_type(bits, dtype)


WHOLE_POWERS = (-127, 128)
"""The float32 exponents `whole_power2` takes, its least `+0`'s and its largest infinity's."""


def whole_power2(n: jax.Array) -> jax.Array:
    """`2^n` in float32 for an integral float32 `n` from -127 to 128 (`WHOLE_POWERS`), `exact_power2`'s value
    there (+0 at -127, infinity at 128), from no integer conversion: `n + 2^23 + 127` is an integer in
    [2^23, 2^24) and so exact, its significand's low bits `n + 127`, which a left shift sets in the
    exponent field (the leading bits shift out). A float's conversion to an integer lowers in a Mosaic GPU
    kernel to two clamps and a conversion (FS-CONV-SASS1), and `exact_power2` takes an integer; this is an
    add and a shift. Its domain is the caller's to hold, by a clip or a bound of its own
    (`precision.power2`'s integral halves): a non-integral `n` rounds to the nearest power, and one past
    either end, or a NaN, sets the shifted bits in the sign or the exponent field as they fall, no power."""
    biased = jnp.asarray(n, jnp.float32) + np.float32(2.0 ** 23 - WHOLE_POWERS[0])
    bits = jax.lax.bitcast_convert_type(biased, jnp.int32)
    return jax.lax.bitcast_convert_type(jax.lax.shift_left(bits, jnp.full_like(bits, 23)), jnp.float32)


def two_factor_reach(dtype: DTypeLike) -> int:
    """The largest `reach` `precision.power2` takes as two factors in `dtype`, both halves of any `k` within
    it normal powers."""
    limits = jnp.finfo(dtype)
    return 2 * min(-limits.minexp, limits.maxexp - 1)


TWO_FACTOR_REACH = two_factor_reach(jnp.float32)
"""`two_factor_reach` of float32, 252: a caller whose `k` stays within it states it for two factors."""


def dtype_lossless_in(src_dtype: DTypeLike, dst_dtype: DTypeLike) -> bool:
    """Whether every finite value (normal or subnormal) of `src_dtype` is exact in `dst_dtype`: the same
    dtype, or two floating dtypes whose `dst_dtype` has as many significand bits, as wide a normal exponent
    range, as small a least subnormal and finite extrema as wide. Never an integer's (int32 to float32 rounds
    2**24 + 1), and no promotion is asked (a float8 against float32 has none)."""
    src_dt, dst_dt = jnp.dtype(src_dtype), jnp.dtype(dst_dtype)
    if src_dt == dst_dt:
        return True
    if not (jnp.issubdtype(src_dt, jnp.floating) and jnp.issubdtype(dst_dt, jnp.floating)):
        return False
    src, dst = jnp.finfo(src_dt), jnp.finfo(dst_dt)
    return (int(src.nmant) <= int(dst.nmant)
            and int(src.minexp) >= int(dst.minexp)
            and int(src.minexp) - int(src.nmant) >= int(dst.minexp) - int(dst.nmant)
            and int(src.maxexp) <= int(dst.maxexp)
            and float(src.min) >= float(dst.min) and float(src.max) <= float(dst.max))


def _raw_word(x: jax.Array) -> jax.Array:
    return jax.lax.bitcast_convert_type(x, jnp.dtype(f"uint{jnp.finfo(x.dtype).bits}"))


def stored_zero(x: jax.Array) -> jax.Array:
    """Whether an IEEE value stores either zero, rather than a subnormal a comparison may flush: its word read
    past an optimization barrier, so no compiler sees the integer test of a float's bits it folds back to a
    float compare, which a flushing CPU reads a subnormal as zero by (in one fused computation the masked
    word's test, and the exponent and fraction fields' apart, read `2^-127` as zero: train 1466's head
    review). A complex value's both parts."""
    if jnp.iscomplexobj(x):
        return stored_zero(jnp.real(x)) & stored_zero(jnp.imag(x))
    words = jax.lax.optimization_barrier(_raw_word(x))
    magnitude = (1 << (jnp.finfo(x.dtype).bits - 1)) - 1
    return (words & words.dtype.type(magnitude)) == 0


@nested
def raw_fields(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """A float `x`'s bits as the unsigned integer of its width (a format a byte or wider), and its raw fields
    in that type: its sign bit in place (0 in a format with none, E8M0), its biased exponent shifted down
    and its fraction, `(bits, sign, biased, fraction)`. The one reader of a float's fields: a subnormal's
    normalization (`float_bits`) and a result's rounding (`lowered_rounded`, `precision`'s division) are
    their callers'."""
    limits = jnp.finfo(x.dtype)
    bits = _raw_word(x)
    word = bits.dtype
    signed = limits.bits - limits.nexp - limits.nmant
    # The exponent's field by its width (`nexp`): a format with no infinity (E4M3) holds finite values in
    # its top binade, past IEEE's `maxexp`.
    return (bits, bits & word.type(signed << (limits.bits - 1)),
            (bits >> word.type(limits.nmant)) & word.type((1 << limits.nexp) - 1),
            bits & word.type((1 << limits.nmant) - 1))


def largest_magnitude(x: jax.Array, axis: int | tuple[int, ...] | None = None, *,
                      keepdims: bool = False) -> jax.Array:
    """`x`'s largest magnitude along `axis`, in `x`'s type and placement, as IEEE's maximum of `abs(x)` takes
    it, reduced on its words (`raw_fields`' bits, the sign cleared), which order as their magnitudes do: a
    NaN's above infinity's above every finite one's, -0's +0's. So it is exact at every width on every
    platform, where a float maximum is not: a flushing platform's (XLA's CPU) reads a subnormal as zero, and
    XLA:CPU's YNNPACK reduction drops a NaN as its neighbours' values fall (row 14083's train 1477: a NaN
    among normal draws read 2.53, among ones NaN). The one block maximum a quantizer
    (`fake_quant.fp8_scaled_blocks`, `projections.blocks_quantized`, `formats.MxFp8.quantized`,
    `bits.nvfp4_coded`'s tensor) and the GEMM's
    quantizing epilogue (`quantized._block_max`) read. Its derivative is a word's, zero: each reader takes it
    into a scale read from its bits (`fake_quant.fp8_block_scale`'s power of two, `formats.mxfp8_scale_bytes`'
    exponent), whose derivative is zero as the float maximum's was there, and `bits.nvfp4_coded`'s tensor
    scale and `fake_quant.fp8_block_cast`'s block scales, quotients of it, keep the maximum's own
    (`fake_quant.largest_peak`). A float64 one's words read in x64 whatever x64 scope it is called in
    (outside one, a 64-bit word is two 32-bit ones)."""
    with jax.enable_x64(new_val=True) if x.dtype == np.dtype(np.float64) else contextlib.nullcontext():
        peak = jnp.max(magnitude_words(x), axis=axis, keepdims=keepdims)
        return jax.lax.bitcast_convert_type(peak, x.dtype)


def magnitude_words(x: jax.Array) -> jax.Array:
    """Each of `x`'s magnitudes as an unsigned word of its width that orders as the magnitude does
    (`raw_fields`' bits, the sign cleared): a NaN's above infinity's above every finite one's, -0's +0's; an
    FNUZ format's NaN, its sign bit alone, kept whole, above every magnitude's. Any reduction of them by
    integer maximum (`largest_magnitude`'s, a kernel's row reduction, `quantized._block_max`) bitcast back is
    the largest magnitude; a float64 `x`'s read in x64 (its caller's scope)."""
    words, sign, _, _ = raw_fields(x)
    magnitude = words ^ sign
    if _sign_bit_nan(x.dtype):
        nan = words.dtype.type(1 << (jnp.finfo(x.dtype).bits - 1))
        magnitude = jnp.where(words == nan, words, magnitude)
    return magnitude


def _sign_bit_nan(dtype) -> bool:
    """Whether a float format's word of its sign bit alone is a NaN (the FNUZ formats', which hold no -0),
    read off its own encoding."""
    bits = jnp.finfo(dtype).bits
    return bool(np.isnan(np.asarray(1 << (bits - 1), f"uint{bits}").view(dtype).astype(np.float32)))


def next_up(x: jax.Array) -> jax.Array:
    """`x`'s neighbour toward +inf (`numpy.nextafter(x, inf)`), an integer step of its bits: -0 read as +0,
    whose word plus one is the least positive subnormal, a negative value's word one less and any other's one
    more; +inf and a NaN themselves. Mosaic GPU's Warpgroup semantics lower no `nextafter` (upstream's, which
    Dew's JAX build carries no rule for since 0.12.1). No test of zero beside the sign's one word: XLA:CPU's
    LLVM folds a word's test for either zero into a float comparison with zero, which its flush to zero reads
    a subnormal as (jax 0.12.1: every subnormal stepped as zero)."""
    limits = jnp.finfo(x.dtype)
    words = _raw_word(x)
    unsigned = words.dtype.type
    sign = unsigned(1 << (limits.bits - 1))
    words = jnp.where(words == sign, unsigned(0), words)
    stepped = jnp.where(words >= sign, words - unsigned(1), words + unsigned(1))
    infinity = unsigned(((1 << limits.nexp) - 1) << limits.nmant)
    return jnp.where(jnp.isnan(x) | (words == infinity), x, jax.lax.bitcast_convert_type(stepped, x.dtype))


def split_bits(dtype) -> tuple[type, int, int]:
    """A float's significand split for `precision.two_product`'s `bit_split` and `aligned_sum`'s digits: its
    unsigned bits' type, the mask keeping its high part and the low bits masked, `p - floor(p / 2)` of its
    `p`, so its high part holds `floor(p / 2)` bits. An even `p`'s truncated remainder holds the other half
    (fp32's 12, bfloat16's 4); an odd `p`'s would hold one bit more (float64's 27, float16's 6), its low
    parts' product past `p` bits, so the cut rounds to nearest there (`precision`'s `_odd`), its remainder
    signed and at most half the high part's last bit: every product of two parts exact (Dekker's)."""
    limits = jnp.finfo(dtype)
    unsigned = np.dtype(f"uint{limits.bits}").type
    low = (limits.nmant + 2) // 2
    return unsigned, ~((1 << low) - 1) & np.iinfo(unsigned).max, low


@nested
def float_bits(x: jax.Array) -> tuple[jax.Array, ...]:
    """A float `x` of IEEE's binary formats (fp16, bfloat16, fp32, float64) from its bits, each a signed
    integer of its width: its sign bit, its biased exponent, its fraction, its fraction normalized as a
    normal one's (a subnormal's leading bit moved up to the implicit bit's place and dropped) and its binary
    exponent `floor(log2 |x|)`, a subnormal's below the least normal: `(sign, biased, fraction, normalized,
    exponent)`. Read from its bits, a subnormal is kept where a process's float multiply flushes a subnormal
    operand (XLA's CPU, row 4023): the one reading `binade_of`, `raised_exactly`, `widened_exactly` and
    `aligned_sum` take."""
    limits = jnp.finfo(x.dtype)
    signed = jnp.dtype(f"int{limits.bits}")
    bias, width = limits.maxexp - 1, limits.nmant
    _, sign, biased, fraction = (jax.lax.bitcast_convert_type(field, signed) for field in raw_fields(x))
    up = jnp.clip(width - (limits.bits - 1 - jax.lax.clz(fraction)), 0, width)
    normalized = jnp.where(biased > 0, fraction, (fraction << up) & ((1 << width) - 1))
    exponent = jnp.where(biased > 0, biased - bias, limits.minexp - up)
    return sign, biased, fraction, normalized, exponent


def binade_of(x: jax.Array) -> jax.Array:
    """`floor(log2(|x|))` of an fp32 `x` from its bits (`float_bits`), int32, a subnormal's by its
    significand's leading bit (its arithmetic on a process that flushes subnormal operands reads none of
    it), -1024 for zero."""
    _, biased, fraction, _, exponent = float_bits(x.astype(jnp.float32))
    return jnp.where((biased == 0) & (fraction == 0), -1024, exponent).astype(jnp.int32)


@nested
def raised_exactly(x: jax.Array, k: jax.Array) -> jax.Array:
    """An fp32 `x` times `2^k` (`k` int32, at least 0, broadcast against `x`), exactly, from its bits: a
    subnormal `x` normalized by its significand's leading bit, so a process whose float32 multiply flushes a
    subnormal operand (XLA's CPU, row 4023) still raises it. The result at most fp32's largest; an infinity
    or NaN as it is."""
    sign, biased, fraction, normalized, exponent = float_bits(x.astype(jnp.float32))
    target = exponent + k
    normal = sign | (jnp.clip(target + 127, 1, 254) << 23) | normalized
    # Still below the least normal: the subnormal's significand shifted up by `k`.
    below = sign | (fraction << jnp.clip(k, 0, 31))
    raised = jnp.where(target >= -126, normal, below)
    kept = (biased == 0xFF) | ((biased == 0) & (fraction == 0))
    return jnp.where(kept, x.astype(jnp.float32), jax.lax.bitcast_convert_type(raised, jnp.float32))


def significand_product(left: jax.Array, right: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The exact product of two significands under `2**24` each (int32 or uint32, the halves of their own
    dtype), as its high and low 24-bit halves (`high * 2**24 + low`), from 12-bit pieces whose every partial
    product and sum stays under `2**31`: the one exact float32 significand multiply, an owed product's
    (`owed_product`) and a GEMM rescue's (`templates.gemm.factored`)."""
    a_l, b_l, a_r, b_r = left >> 12, left & 0xFFF, right >> 12, right & 0xFFF
    middle = a_l * b_r + b_l * a_r
    low = b_l * b_r + ((middle & 0xFFF) << 12)
    high = a_l * a_r + (middle >> 12) + (low >> 24)
    return high, low & 0xFFFFFF


def owed_product(left: jax.Array, right: jax.Array, owed: jax.Array | int) -> jax.Array:
    """`left * right * 2**owed` (`left` bfloat16 or float32, `right` float32, broadcast; `owed` int32, either
    sign, past `EXPONENT_REACH` held at it) rounded once to nearest even into float32, however far below the
    least normal, and past the largest finite an infinity of the product's sign: the exact product of their
    significands formed in integer arithmetic on their fields, its exponents carried apart, and rounded once
    (`rounded_binary`), so a process whose float32 arithmetic flushes a subnormal operand or result (XLA's
    CPU, row 4023) still returns it; a non-finite operand's product IEEE's, read off the operands' bits.
    The one rule of an owed scaled product: a stored bfloat16 decode times its scale (`dew.quantization`'s,
    row 11807) and a GEMM product times its factor (`templates.gemm.factored`'s). A float32 multiply
    rounds a result below the least normal twice where its operands' significands are wider than the
    result's (to 24 bits, then to the subnormal's), or flushes it: 1.5 times 0.25 times 2^-126 (1 + 7
    2^-23) is 3145730.625 2^-149, `0x00300003` once rounded, `0x00300002` twice; and the owed power applied
    to a factor alone first overflows a finite product's (row 11740's review). A bfloat16 operand's product
    (8 bits times 24) is under 2^32 whole; a float32's, of significands normalized (a subnormal's leading
    bit raised to the implicit bit's place: train 1437's review), is carried as its 32 leading bits and the
    sign of the rest, which decides a tie alone (`rounded_binary`'s `tail`)."""
    left, right = jnp.broadcast_arrays(left, jnp.asarray(right, jnp.float32))
    owed = jnp.clip(owed, -EXPONENT_REACH, EXPONENT_REACH)
    _, sign_l, biased_l, fraction_l = (field.astype(jnp.uint32) for field in raw_fields(left))
    _, sign_r, biased_r, fraction_r = raw_fields(right)
    if jnp.finfo(left.dtype).nmant <= 8:
        # Each a whole significand times a power of two, a subnormal's at the least normal's exponent.
        whole_l = jnp.where(biased_l > 0, fraction_l | np.uint32(1 << 7), fraction_l)
        whole_r = jnp.where(biased_r > 0, fraction_r | np.uint32(1 << 23), fraction_r)
        significand, tail = whole_l * whole_r, 0
        exponent = ((jnp.maximum(biased_l.astype(jnp.int32), 1) - 134)
                    + (jnp.maximum(biased_r.astype(jnp.int32), 1) - 150) + owed)
    else:
        # Each significand normalized to 24 bits at its binade (`float_bits`); their 48-bit product's 32
        # leading bits kept and the rest's sign its tail.
        (*_, normalized_l, exponent_l), (*_, normalized_r, exponent_r) = float_bits(left), float_bits(right)
        whole_l, whole_r = (np.uint32(1 << 23) | each.astype(jnp.uint32)
                            for each in (normalized_l, normalized_r))
        high, low = significand_product(whole_l, whole_r)
        significand = (high << np.uint32(8)) | (low >> np.uint32(16))
        tail = ((low & np.uint32(0xFFFF)) != 0).astype(jnp.int32)
        exponent = exponent_l.astype(jnp.int32) + exponent_r.astype(jnp.int32) - 46 + 16 + owed
    special_l = np.uint32((1 << jnp.finfo(left.dtype).nexp) - 1)
    infinite_l = (biased_l == special_l) & (fraction_l == 0)
    infinite_r = (biased_r == 0xFF) & (fraction_r == 0)
    zero_l, zero_r = (biased_l == 0) & (fraction_l == 0), (biased_r == 0) & (fraction_r == 0)
    nan = (((biased_l == special_l) & ~infinite_l) | ((biased_r == 0xFF) & ~infinite_r)
           | (infinite_l & zero_r) | (infinite_r & zero_l))
    # A zero operand's product a zero of the product's sign (its normalized significand reads one).
    significand = jnp.where(zero_l | zero_r, np.uint32(0), significand)
    sign = (sign_l << np.uint32(32 - jnp.finfo(left.dtype).bits)) ^ sign_r
    return rounded_binary(sign, significand, exponent, jnp.float32, tail=tail,
                          infinite=infinite_l | infinite_r, nan=nan)


def rounded_float32(sign: jax.Array, significand: jax.Array, exponent: jax.Array, *,
                    last: jax.Array | None = None, infinite: jax.Array | bool = False,
                    nan: jax.Array | bool = False) -> jax.Array:
    """The float32 nearest `significand * 2^exponent` (`significand` uint32, any width under 2^32; `exponent`
    int32), signed by `sign` (uint32, the sign bit in place), rounded once to nearest even at the result's
    last place: 24 bits below its leading one, or the least subnormal's however far below the least normal,
    past the largest finite an infinity; a zero significand a zero of its sign. In integer arithmetic on the
    bits, so a process whose float32 arithmetic flushes a subnormal (XLA's CPU, row 4023) still returns it.
    A value its caller's operands' bits make non-finite is its: an infinity of `sign` where `infinite`, a
    NaN where `nan` (row 11795: classified on the bits, where a float32 multiply flushed a subnormal operand
    first). The result's last place, where a caller knows it (`last`: a normal significand of 24 bits'
    exponent, or below the least normal the least subnormal's), is its; else the leading one's position
    found (`_bit_length`). An exponent past float32's every place, either way, holds as one at its edge
    (`EXPONENT_REACH`: no int32 sum of it wraps). The one rounding of an exact value into float32
    (`lowered_rounded`'s, `dew.quantization.packed_values`'s, row 11807)."""
    return rounded_binary(sign, significand, exponent, jnp.float32, last=last, infinite=infinite, nan=nan)


@functools.partial(nested, static_argnames=('dtype',))
def rounded_binary(sign: jax.Array, significand: jax.Array, exponent: jax.Array, dtype: DTypeLike, *,
                   tail: jax.Array | int = 0, last: jax.Array | None = None,
                   infinite: jax.Array | bool = False, nan: jax.Array | bool = False) -> jax.Array:
    """Round an unsigned significand times a binary power to the nearest IEEE value, ties to even.

    The significand and sign use uint32 for destinations through float32 and uint64 for float64,
    with the sign at the top of that word. A tail smaller than half an input unit can only break a
    midpoint when bits are discarded; its sign is relative to the magnitude.
    """
    limits = jnp.finfo(dtype)
    mantissa = limits.nmant
    bias = 1 - limits.minexp
    least = limits.minexp - mantissa
    special = 2 * bias + 1
    width = max(32, limits.bits)
    word = np.uint64 if width == 64 else np.uint32
    infinity = word(special << mantissa)
    exponent = jnp.clip(exponent, -EXPONENT_REACH, EXPONENT_REACH)
    last = (jnp.maximum(exponent + _bit_length(significand) - (mantissa + 1), least) if last is None
            else jnp.clip(last, least, EXPONENT_REACH))
    drop = last - exponent
    shift = jnp.clip(drop, 1, width - 1).astype(word)
    kept = jnp.where(drop <= 0, significand << jnp.clip(-drop, 0, width - 1).astype(word),
                     jnp.where(drop < width, significand >> shift, word(0)))
    rest = significand & ((word(1) << shift) - word(1))
    half = word(1) << (shift - word(1))
    odd = (kept & word(1)) == word(1)
    midpoint = (tail > 0) | ((tail == 0) & odd)
    far_half = word(1 << (width - 1))
    up = (((drop >= 1) & (drop < width) & ((rest > half) | ((rest == half) & midpoint)))
          | ((drop == width) & ((significand > far_half) | ((significand == far_half) & (tail > 0)))))
    kept = kept + up.astype(word)
    # A rounded significand's carry becomes the next binade, including from subnormal to normal,
    # or from the last finite binade to infinity.
    biased = last + bias + mantissa
    magnitude = jnp.where(biased >= special, infinity,
                          (jnp.clip(biased, 1, special - 1).astype(word) << word(mantissa)) + kept
                          - word(1 << mantissa))
    if limits.bits != width:
        sign = sign >> word(width - limits.bits)
    bits = sign | jnp.where(significand == 0, word(0), magnitude)
    bits = jnp.where(nan, word(quiet_nan_bits(dtype)), jnp.where(infinite, sign | infinity, bits))
    return jax.lax.bitcast_convert_type(bits.astype(f"uint{limits.bits}"), dtype)


def narrowed_float32(x: jax.Array) -> jax.Array:
    """A float64 `x` rounded once to the nearest float32, ties to even, below the least normal on the
    subnormal grid (`rounded_binary` on its bits), where a flushing platform's convert (XLA's CPU) drops a
    subnormal to zero; past the largest finite an infinity, an infinity its own, a NaN a quiet one. The
    narrowing is a linear map (`generation.linear_map`), as `widened_exactly`'s widening is: its tangent
    the tangent narrowed alike, a cast's derivative (an NVFP4 tensor scale's at a float64 truth's width:
    row 14083's review), its transpose the cotangent widened exactly (`widened_exactly`, whose transpose from
    float64 to float32 is this narrowing), so every order of reverse mode rounds on the bits. It reads `x`
    in x64 whatever x64 scope it is called in."""
    from dew.nn.kernels.generation import linear_map

    def apply(_, moving):
        # Traced where JAX evaluates the map, which may lie outside its caller's x64 scope; a reduced or
        # unreduced placement's each device's part (train 1455's review: no bit operation has its rule).
        return _bitwise(_narrowed_bits, moving, wide=True)

    def pullback(_, cotangent):
        # The cotangent widened from its bits, a subnormal float32 one kept, which a flushing convert zeroes
        # (train 1455's review), placed as it is, into float64 whatever scope a pullback runs in. A batch's
        # cotangents each widened before they are summed, in float64 (no `summed_first`: two of 2^127 summed
        # in float32 first were an infinity, not 2^128; train 1468's review).
        with jax.enable_x64(new_val=True):
            return widened_exactly(cotangent, jnp.float64)

    # Outside x64 a float64 array asked for as float64 is converted to float32 first, whose bits the
    # narrowing then reads as a float64's (train 1461's review: 1.0 made in x64 and narrowed after it, 0).
    with jax.enable_x64(new_val=True):
        x = jnp.asarray(x, jnp.float64)
        narrowed = jax.typeof(x).update(dtype=jnp.dtype(jnp.float32), weak_type=False)
        return linear_map(apply, pullback, (), x, out_aval=narrowed)


def _narrowed_bits(x: jax.Array) -> jax.Array:
    """`narrowed_float32`'s rounding of float64 `x` on its bits."""
    _, sign, biased, fraction = raw_fields(x)
    significand = fraction | jnp.where(biased > 0, np.uint64(1 << 52), np.uint64(0))
    # Its 32 leading bits of 53 and whether any below them is set, which decides a tie alone.
    top = (significand >> np.uint64(21)).astype(jnp.uint32)
    tail = ((significand & np.uint64((1 << 21) - 1)) != 0).astype(jnp.int32)
    exponent = jnp.maximum(biased.astype(jnp.int32), 1) - 1075 + 21
    special = biased == 0x7FF
    # A normal's leading bit is bit 31 of `top`, its last place 23 below it, or the least subnormal's (no
    # float64 subnormal rounds to a nonzero float32): no search for it.
    limits = jnp.finfo(jnp.float32)
    last = jnp.maximum(exponent + 31 - limits.nmant, limits.minexp - limits.nmant)
    return rounded_binary((sign >> np.uint64(32)).astype(jnp.uint32), top, exponent, jnp.float32, tail=tail,
                          last=last, infinite=special & (fraction == 0), nan=special & (fraction != 0))


def quiet_nan_bits(dtype: DTypeLike) -> int:
    """The bits of `dtype`'s positive quiet NaN, an IEEE binary format: its exponent all ones and its
    mantissa's leading bit alone (`0x7FC00000` for float32), the NaN a cast of one gives."""
    limits = jnp.finfo(dtype)
    return (((1 << limits.nexp) - 1) << limits.nmant) | (1 << (limits.nmant - 1))


def quiet_nan(negative: jax.Array, dtype: DTypeLike) -> jax.Array:
    """`dtype`'s quiet NaN (`quiet_nan_bits`) signed where `negative` holds, for each of its entries: the one
    constructor of a signed NaN a stored decoder lands (a minifloat's NaN codes, a scale's, an MXFP8
    block's); which NaN carries a sign is its caller's policy."""
    limits = jnp.finfo(dtype)
    word = jnp.dtype(f"uint{limits.bits}")
    signs = jnp.asarray(negative).astype(word) << word.type(limits.bits - 1)
    bits = word.type(quiet_nan_bits(dtype)) | signs
    return jax.lax.bitcast_convert_type(bits, dtype)


EXPONENT_REACH = 1 << 16
"""An exponent's reach in `rounded_float32`: past float32's every place by far either way (a significand under
2^32 times 2^±65536 a zero or an infinity), and far from int32's edge, so its sums never wrap (row 11807's
review: `last + 150` wrapped at 2^31 - 1, a minimal normal in place of an infinity)."""


def _bit_length(x: jax.Array) -> jax.Array:
    """Number of significant bits of an unsigned word (zero for zero), using only shifts and compares:
    some kernel lowerings, including Triton, have no count of leading zeros."""
    length = jnp.zeros(x.shape, jnp.int32)
    word = x.dtype.type
    for width in ((32, 16, 8, 4, 2, 1) if x.dtype == jnp.uint64 else (16, 8, 4, 2, 1)):
        high = (x >> word(width)) != 0
        x = jnp.where(high, x >> word(width), x)
        length = length + jnp.where(high, width, 0).astype(jnp.int32)
    return length + (x != 0).astype(jnp.int32)


@nested
def lowered_rounded(x: jax.Array, k: jax.Array) -> jax.Array:
    """`x` (fp32) times `2^-k` (`k` int32, at least 0, broadcast against `x`) rounded once to nearest even
    into fp32 however far below its least normal (`rounded_float32`): a process whose float32 multiply or
    conversion flushes a subnormal result (XLA's CPU, per primitive, row 4023) still returns it, as an IEEE
    multiply by the power of two would; an infinity returns as it is, a NaN as a NaN."""
    _, sign, biased, fraction = raw_fields(x.astype(jnp.float32))
    biased = biased.astype(jnp.int32)
    # A subnormal `x` holds its significand at the least normal's exponent, its leading bit none.
    significand = jnp.where(biased > 0, fraction | np.uint32(0x800000), fraction)
    top = biased == 0xFF
    # Lowered by at most every place there is: no difference of exponents wraps (row 11807's review).
    exponent = jnp.maximum(biased, 1) - 150 - jnp.clip(k, 0, EXPONENT_REACH)
    # A normal's 24 bits keep their last place; a subnormal's fewer, or any lowered below the least normal,
    # round at the least subnormal's: no leading one to search for.
    return rounded_float32(sign, significand, exponent, last=jnp.maximum(exponent, -149),
                           infinite=top & (fraction == 0), nan=top & (fraction != 0))


WIDENED = frozenset(map(jnp.dtype, (jnp.float16, jnp.bfloat16, jnp.float32)))
"""The formats `widened_exactly` widens from their bits: IEEE's binary ones a hardware conversion reads as a
float, flushing a subnormal where its process does (XLA:CPU's float32 to float64). An 8-bit or narrower
float converts by integer arithmetic, a fraction's bits moved, exactly as it is."""


def widened_exactly(x: jax.typing.ArrayLike, dtype: DTypeLike) -> jax.Array:
    """`x` in `dtype`, exactly.

    It widens an array of a `WIDENED` format (fp16, bfloat16, float32) into float32 or float64 wider than
    it. A subnormal `x` is set in `dtype`'s bits from `float_bits`' reading of it, so a process whose
    conversion flushes subnormals (XLA's CPU, rows 4023 and 8966) still widens it. A normal `x` is
    converted. Any other `x` (a host scalar, an integer, an 8-bit or sub-byte float, a narrowing) is
    converted as `jnp.asarray` converts it.

    The widening is a linear map (`generation.linear_map`). Its transpose casts the cotangent back to `x`'s
    type (`cast_back`), so a product's linear map that widens its operands transposes it however JAX
    reaches it; a float32's from float64 through the exact narrowing first (`narrowed_float32`, whose own
    transpose is this widening), so every order of reverse mode rounds on the bits, a subnormal kept where a
    flushing convert zeroed it (row 14083's review; train 1468's: one exact widening, the pair's). Its
    result is strongly typed, as an explicit conversion's is."""
    if not isinstance(x, jax.Array | np.ndarray) or not _widens(jnp.dtype(x.dtype), jnp.dtype(dtype)):
        return jnp.asarray(x, dtype)
    # The destination as JAX resolves an explicit request (x64, or its explicit dtypes allowed without it).
    resolved = np.dtype(jax.eval_shape(lambda: jnp.zeros((), dtype)).dtype)
    if not _widens(jnp.dtype(x.dtype), resolved):
        return jnp.asarray(x, resolved)
    # Put the linear rule *inside* the device map: a pending sum's cotangent has the dual placement,
    # which JAX's linear transpose of a global custom map would compare to its primal placement.
    return _bitwise(lambda part: _widened_array(part, resolved), jnp.asarray(x),
                    wide=resolved == np.dtype(np.float64))


def _widened_array(x: jax.Array, resolved: np.dtype) -> jax.Array:
    from dew.nn.kernels.generation import linear_map

    source = jax.typeof(x)

    def apply(_, moving):
        # Traced where JAX evaluates the map, which may lie outside its caller's x64 scope (`float64_sum`'s).
        with jax.enable_x64() if resolved == np.dtype(np.float64) else contextlib.nullcontext():
            return _widened_bits(moving, resolved)
    exact = source.dtype == np.dtype(np.float32) and resolved == np.dtype(np.float64)

    def pullback(_, cotangent):
        return cast_back(narrowed_float32(cotangent) if exact else cotangent, source)
    # Its type strong, as an explicit conversion's: a weak one would yield to a strong float32 it meets.
    return linear_map(apply, pullback, (), x, out_aval=source.update(dtype=resolved, weak_type=False),
                      summed_first=True)


def _bitwise(fn, moving: jax.Array, *, wide: bool) -> jax.Array:
    """`fn(moving)`, a map on its bits (`widened_exactly`'s, `narrowed_float32`'s), in x64 where `wide`
    whatever x64 scope a map is traced in; over an Explicit placement holding reduced or unreduced axes,
    each device's own part (`shard_map`), as no bit operation has a rule for them."""
    with jax.enable_x64(new_val=True) if wide else contextlib.nullcontext():
        sharding = jax.typeof(moving).sharding
        if isinstance(sharding, jax.sharding.NamedSharding) and (
                sharding.spec.reduced or sharding.spec.unreduced):
            axes = frozenset(sharding.spec.reduced) | frozenset(sharding.spec.unreduced)
            spec = sharding.spec.update(partitions=())
            with jax.sharding.use_abstract_mesh(sharding.mesh.abstract_mesh):
                return jax.shard_map(fn, mesh=sharding.mesh, in_specs=spec, out_specs=spec, axis_names=axes,
                                     check_vma=False)(moving)
        return fn(moving)


def cast_back(cotangent: jax.Array, source: ShapedArray) -> jax.Array:
    """The cotangent of a cast from `source` (an aval) to `cotangent`'s type, as JAX transposes the cast: in
    `source`'s type, its weakness kept, traced in x64 where the cotangent is float64, whatever x64 scope a
    pullback runs in."""
    wide = cotangent.dtype == np.dtype(np.float64)
    with jax.enable_x64(new_val=True) if wide else contextlib.nullcontext():
        sharding = source.sharding
        if isinstance(sharding, jax.sharding.NamedSharding) and (
                sharding.spec.reduced or sharding.spec.unreduced):
            # `jax.linear_transpose` typechecks cotangents against `out_avals` instead of
            # `out_avals.to_ct_aval()`, rejecting `{U:...}` for a `{R:...}` source; `astype`'s
            # `convert_element_type` preserves the cotangent's sharding and unreduced/reduced axes.
            return cotangent if cotangent.dtype == jax.dtypes.float0 else cotangent.astype(source.dtype)
        # The source's own aval: its placement, manual axes and weakness, which the transpose restores.
        (back,) = jax.linear_transpose(lambda moving: moving.astype(cotangent.dtype), source)(cotangent)
    return back


def _widens(source: np.dtype, target: np.dtype) -> bool:
    """Whether `widened_exactly` sets `source`'s values in `target`'s bits: a `WIDENED` format into float32
    or float64 wider than it."""
    return (source in WIDENED and target in (np.dtype(np.float32), np.dtype(np.float64))
            and np.finfo(target).bits > jnp.finfo(source).bits)


def _widened_bits(x: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """`widened_exactly`'s map: a subnormal `x` placed in `dtype` from `float_bits`' reading, a normal one
    converted. Where every subnormal of `x`'s format is a normal number of `dtype` (float32's and fp16's in
    float64, fp16's in float32), it is its fraction, an integer converted exactly, times the format's least
    subnormal, a power of two `dtype` holds normally: no step of it a subnormal, which a flushing process
    would drop, and a fifth of the operations of setting its bits (row 13308: 121 operations a sum's two
    operands, 33k of a GLM-5 cell's 104k)."""
    source, target = jnp.finfo(x.dtype), jnp.finfo(dtype)
    least = int(source.minexp) - int(source.nmant)
    if least >= int(target.minexp):
        _, sign, biased, fraction = raw_fields(x)
        magnitude = fraction.astype(dtype) * np.asarray(2.0 ** least, dtype)
        return jnp.where(biased == 0, jnp.where(sign != 0, -magnitude, magnitude), x.astype(dtype))
    word = jnp.dtype(f"uint{target.bits}")
    sign, biased, fraction, normalized, exponent = float_bits(x)
    normal = (((exponent + (1 << (target.nexp - 1)) - 1).astype(word) << word.type(target.nmant))
              | (normalized.astype(word) << word.type(target.nmant - source.nmant)))
    least = int(source.minexp) - int(source.nmant)
    tiny = fraction.astype(word) << word.type(least - (int(target.minexp) - int(target.nmant)))
    held = jnp.where(fraction == 0, word.type(0), jnp.where(exponent >= target.minexp, normal, tiny))
    signed = (sign != 0).astype(word) << word.type(target.bits - 1)
    subnormal = jax.lax.bitcast_convert_type(signed | held, dtype)
    return jnp.where(biased == 0, subnormal, x.astype(dtype))
