"""fp32 division correctly rounded on every backend (`correctly_rounded_divide`, a primitive of its own,
`correctly_rounded_divide_p`: in float64 on a CPU, `software_divide` elsewhere), however far below the
normal range (`lowered_divide`), its derivatives dividing as it does (the denominator's by
`binades.over_denominator`), and PyTorch's division by a rate (`divided`): `dew.nn.precision`'s division,
which it re-exports."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import ad_util, dispatch
from jax.extend.mlir import ir
from jax.interpreters import ad, batching, mlir

from dew.nn.binades import over_denominator, stood_in
from dew.nn.derivative_kinds import Protected
from dew.nn.derivatives import bound_span, contracted
from dew.nn.division_primitive import EXACTLY_DIVIDED, correctly_rounded_divide_p, exactly_divided_p
from dew.nn.float_bits import (
    _widened_bits,
    exact_power2,
    float_bits,
    lowered_rounded,
    quiet_nan_bits,
    raised_exactly,
    raw_fields,
    stored_zero,
)
from dew.nn.programs import UNROUNDED, register_entrywise


def software_divide(numerator: jax.typing.ArrayLike,
                              denominator: jax.typing.ArrayLike) -> jax.Array:
    """The correctly rounded fp32 quotient, IEEE division's, on XLA's approximate
    dividers too: XLA:CPU rewrites a division by a broadcast into a multiplication
    by its reciprocal (openxla/xla#51148), and XLA:GPU's fp32 a / b is off IEEE on
    30 to 50% of quotients (DIVIDE-a100, DIVIDE-h100 receipts), where a quantizer's
    scales and a diffusion schedule's states must round as the reference's host or
    CUDA division does (compressed-tensors' NVFP4, the FP8 block cast, PyTorch's
    schedulers).

    Each operand's significand, its fraction bits under the exponent of one, in
    [1, 2), divides apart from its exponent field (`_rounded_significand`), so
    every intermediate stays normal whatever the operands' range; the fields'
    difference then scales the rounded significand by its exponent bits, exact
    for a normal result. A quotient below the normal range rounds once to the
    subnormal grid: the significand scaled onto that grid rounds to its nearest
    integer, ties to even, the exact residual settling a scaled significand that
    lands on a half, and the integer is the result's bits, which no flush to zero
    reaches. Past the largest float the quotient is infinite. A zero, infinite or
    NaN operand is the division's; a subnormal one, which XLA:CPU reads as zero, is
    normalized from its bits first (`float_bits`), so its quotient is its value's.
    Every step is a bit operation or a float32 operation on normal values, about 140
    operations a quotient where frexp's and nextafter's own special cases took 210
    (row 6312). It is the lowering of a primitive of its own
    (`correctly_rounded_divide`) on every backend but a CPU's (`_float64_quotient`) and
    in a Mosaic GPU kernel, so no pass sees its error-free steps to reassociate them.
    """
    return _divided(numerator, denominator)


def lowered_divide(numerator: jax.Array, denominator: jax.Array, lowered: jax.Array) -> jax.Array:
    """`numerator / denominator * 2^-lowered` (`lowered` int32, at least 0, broadcast), rounded once to fp32
    however far below its least normal (`_divided`, `correctly_rounded_divide`'s): a quotient a CPU flushes
    (row 4023), its numerator raised by `lowered` from its bits by its caller (`raised_exactly`); a subnormal
    operand normalized from its bits as `correctly_rounded_divide`'s is."""
    return _divided(numerator, denominator, lowered)


def _divided(numerator: jax.typing.ArrayLike, denominator: jax.typing.ArrayLike,
             lowered: jax.typing.ArrayLike = 0) -> jax.Array:
    """`correctly_rounded_divide`'s quotient times `2^-lowered`, rounded once
    (`software_divide`); a special operand's division lowered in integers (`lowered_rounded`)."""
    numerator, denominator = jnp.broadcast_arrays(jnp.asarray(numerator, jnp.float32),
                                                  jnp.asarray(denominator, jnp.float32))
    # Raw fields class a special operand; normalized ones divide a subnormal as its value, which XLA's
    # division flushed (2^-149 / 2^-126 is 2^-23, not 0; the 2026-11-26 audit).
    (top_sign, top_biased, top_raw, top_fraction, top_exponent), (
        bottom_sign, bottom_biased, bottom_raw, bottom_fraction, bottom_exponent) = (
        float_bits(value) for value in (numerator, denominator))
    special = (((top_biased == 0) & (top_raw == 0)) | (top_biased == 255)
               | ((bottom_biased == 0) & (bottom_raw == 0)) | (bottom_biased == 255))
    # A special lane's subnormal a one of its sign (-0 / 2^-149 is -0, not a flushed 0 / 0: `stood_in`).
    plain = stood_in(numerator, top_sign, top_biased, top_raw) / stood_in(
        denominator, bottom_sign, bottom_biased, bottom_raw)
    if not (isinstance(lowered, int) and lowered == 0):
        plain = lowered_rounded(plain, jnp.broadcast_to(jnp.asarray(lowered, jnp.int32), plain.shape))
    top_field, bottom_field = top_exponent + 127, bottom_exponent + 127
    top_fraction, bottom_fraction = top_fraction.astype(jnp.uint32), bottom_fraction.astype(jnp.uint32)
    negative = top_sign != bottom_sign
    # A normal operand's significand, exact in [1, 2); any bits give one in that range, so a special
    # lane's steps stay normal too, and its result is the division's.
    top, bottom = (jax.lax.bitcast_convert_type(fraction | np.uint32(0x3F800000), jnp.float32)
                   for fraction in (top_fraction, bottom_fraction))
    significand, residual = _rounded_significand(top, bottom)
    exponent = top_field - bottom_field - lowered
    # The rounded significand's fields (`raw_fields`), a positive normal's: its biased exponent once scaled,
    # 1 to 254 a normal float, set back in its bits.
    bits, _, significand_field, _ = raw_fields(significand)
    field = significand_field.astype(jnp.int32) + exponent
    normal = jax.lax.bitcast_convert_type(bits + jax.lax.bitcast_convert_type(exponent << 23, jnp.uint32),
                                          jnp.float32)
    # Below the normal range: the significand on the grid of 2^-149, a value under 2^23 whose
    # integer part and half are exact in fp32; within the float32 range scaled by 2^shift.
    shift = jnp.clip(exponent + 149, -126, 127)
    scaled = significand * exact_power2(shift, jnp.float32)
    whole = jnp.floor(scaled)
    fraction = scaled - whole
    odd = (whole.astype(jnp.int32) & 1) == 1
    half_up = (residual > 0) | ((residual == 0) & odd)
    up = (fraction > 0.5) | ((fraction == 0.5) & half_up)
    subnormal = jax.lax.bitcast_convert_type((whole.astype(jnp.int32) + up.astype(jnp.int32)),
                                             jnp.float32)
    magnitude = jnp.where(field >= 255, jnp.inf, jnp.where(field >= 1, normal, subnormal))
    signed = jnp.where(negative, -magnitude, magnitude)
    return jnp.where(special, plain, signed)


def short_divide(numerator: jax.typing.ArrayLike, denominator: jax.typing.ArrayLike) -> jax.Array:
    """`correctly_rounded_divide`'s quotient, bit for bit (a NaN float32's quiet one), where `denominator` is
    a positive normal fp32 of at most four significant bits (an e4m3 value, e2m1's largest): in integer
    arithmetic, about 50 operations where the division takes 140 (row 14083: an NVFP4 coding's block ratios
    and codes, a step's coding as many times as its call sites). The numerator's significand (`raw_fields`, a
    subnormal's its fraction), its leading bit moved to bit 30, over the denominator's four bits as integers:
    a 27- or 28-bit quotient and its remainder, rounded once at the result's place, ties to even, on the
    subnormal grid below the normals, past the largest an infinity. A zero or infinite numerator is its own
    quotient, a NaN float32's quiet one, read off its bits (no float division of the tile). Its integer steps
    carry no derivative: a coding's quotients, whose codes have none."""
    word = jnp.uint32
    numerator, denominator = jnp.broadcast_arrays(jnp.asarray(numerator, jnp.float32),
                                                  jnp.asarray(denominator, jnp.float32))
    bits, sign, biased, fraction = raw_fields(numerator)
    biased = biased.astype(jnp.int32)
    significand = fraction | jnp.where(biased > 0, word(0x800000), word(0))
    lead = jax.lax.clz(significand)
    top = significand << (lead - word(1))
    _, _, divisor_biased, divisor_fraction = raw_fields(denominator)
    divisor = (divisor_fraction >> word(20)) | word(8)
    whole, rest = jax.lax.div(top, divisor), jax.lax.rem(top, divisor)
    # `whole` holds the quotient's 27 or 28 leading bits (`wide`); `field` its biased exponent: the
    # numerator's (a subnormal's as one), less the divisor's and the leading bit's move.
    wide = (whole >= word(1 << 27)).astype(jnp.int32)
    field = jnp.maximum(biased, 1) - divisor_biased.astype(jnp.int32) - lead.astype(jnp.int32) + wide + 134
    # 24 bits kept for a normal result, fewer on the subnormal grid; a shift past the quotient's bits keeps
    # none, its rounding half past them too.
    shift = jnp.minimum(3 + wide + jnp.maximum(1 - field, 0), 31).astype(word)
    kept = whole >> shift
    dropped = whole - (kept << shift)
    half = word(1) << (shift - word(1))
    up = (dropped > half) | ((dropped == half) & ((rest != 0) | ((kept & word(1)) == word(1))))
    # The rounded significand added to the exponent field below it, its carry the rounding's own (into the
    # next binade, from the subnormals to the least normal, from the largest to the infinity).
    rounded = ((jnp.clip(field, 1, 254) - 1).astype(word) << word(23)) + kept + up.astype(word)
    # A zero or infinite numerator is its own quotient by a positive finite divisor, a NaN float32's quiet
    # one, whatever its sign or payload, as `float_bits.rounded_binary` gives it (so a coding's NaN lanes
    # encode alike at either width and in a GEMM epilogue's software division: row 14083's review).
    nan = (biased == 255) & (fraction != 0)
    special = (biased == 255) | ((biased == 0) & (fraction == 0))
    own = jnp.where(nan, word(quiet_nan_bits(jnp.float32)), bits)
    value = jnp.where(special, own, jnp.where(field >= 255, word(0x7F800000), rounded) | sign)
    return jax.lax.bitcast_convert_type(value, jnp.float32)


def _significand_quotient(numerator: jax.Array, denominator: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The correctly rounded fp32 quotient of two significands in [1, 2), and the sign of the exact
    quotient's distance from it (+1 above, -1 below, 0 exact).

    A Dekker TwoProduct gives the exact residual of the approximate
    quotient, split into two fp32 values. One residual correction puts the
    quotient within one ulp; comparing its exact residual with each
    neighbour's half-spacing times the divisor chooses nearest-even. Its
    neighbours are its bits' (a positive normal float's next and previous
    floats), and that threshold product is exact because the half-spacing
    is a power of two, every intermediate normal at these magnitudes. The
    rounded quotient's residual is the corrected one's less the move, one
    spacing times the divisor, exact, and within a factor of two of the
    corrected residual where the quotient moves (Sterbenz), so its sign needs
    no further product. Each residual is an error-free step, so the whole is
    one protected span."""
    from dew.nn.precision import two_product, two_sum

    quotient = numerator / denominator
    product, error = two_product(quotient, denominator, bit_split=True, subtract=True)
    residual = (numerator - product) - error
    quotient = quotient + residual / denominator
    product, error = two_product(quotient, denominator, bit_split=True, subtract=True)
    high, low = two_sum(numerator - product, -error)
    bits = jax.lax.bitcast_convert_type(quotient, jnp.uint32)
    above, below = (jax.lax.bitcast_convert_type(bits + step, jnp.float32) for step in (1, -1))
    upper = (above - quotient) * 0.5 * denominator
    lower = (quotient - below) * 0.5 * denominator
    odd = (bits & 1) != 0
    up = (high > upper) | ((high == upper) & ((low > 0) | ((low == 0) & odd)))
    down = (high < -lower) | ((high == -lower) & ((low < 0) | ((low == 0) & odd)))
    rounded = jnp.where(up, above, jnp.where(down, below, quotient))
    # The exact quotient's side of the rounded one: the rounded quotient's exact residual, the numerator
    # less its product with the divisor, which is zero only where the two are equal.
    side = jnp.where(up, (high - 2 * upper) + low, jnp.where(down, (high + 2 * lower) + low, high))
    return rounded, jnp.sign(side)


_rounded_significand = bound_span(Protected(), _significand_quotient)
"""`_significand_quotient` as one span the algebra pass keeps as it is (`dew.nn.derivative_kinds.Protected`),
as reassociation would cancel the residuals its error-free steps keep."""


correctly_rounded_divide_p.def_impl(functools.partial(dispatch.apply_primitive, correctly_rounded_divide_p))
# Its result is typed as JAX types its own division's: the operands' broadcast shape, their dtype, and
# their sharding and varying axes, which a mesh's Explicit axis carries in a value's type.
correctly_rounded_divide_p.def_effectful_abstract_eval(jax.lax.div_p.abstract_eval)
mlir.register_lowering(correctly_rounded_divide_p,
                       mlir.lower_fun(software_divide, multiple_results=False))


def _float64_quotient(numerator: jax.Array, denominator: jax.Array) -> jax.Array:
    """`correctly_rounded_divide`'s quotient on a CPU, `software_divide`'s correctly rounded result and NaN
    class in a fifth of its operations (row 14078: a program of 64 divisions 34,178 StableHLO operations
    against 7,106; a NaN's payload is the CPU's float64 division's): each fp32 operand widened into float64
    exactly (`float_bits._widened_bits`, a subnormal from its fraction, which XLA:CPU's conversion flushes),
    divided once, and the quotient rounded once into fp32. Float64's 53 bits round a quotient of 24-bit
    operands as once (53 >= 2 x 24 + 2), its zeros, infinities and NaNs IEEE division's; the quotient of two
    fp32 values is zero, special or a normal float64 (at least 2^-277), so no step reads or makes a value a
    CPU flushes. The divisor reaches the division at the quotient's shape (a batched division's arrives of
    unit axes) past an optimization barrier, so XLA keeps it a division: it rewrites one by a broadcast or a
    constant as a product by the rounded reciprocal (openxla/xla#51148), whose second rounding, even in
    float64, misses a tie on the subnormal grid (`147 * 2^-149 / 98` is `1.5 * 2^-149`). A normal fp32
    quotient is the conversion's; one below fp32's least normal, which XLA:CPU's conversion flushes, is its
    magnitude scaled onto the subnormal grid (times 2^149, exact) and rounded to the nearest integer, ties to
    even (`rint`): the result's bits, signed as the quotient is. A CPU's float64 is IEEE's whole, which a
    GPU's is at a fraction of its fp32 rate and a TPU's is not, so every other backend divides by
    `software_divide`."""
    numerator, denominator = jnp.broadcast_arrays(numerator, denominator)
    wide = jnp.dtype(jnp.float64)
    with jax.enable_x64(new_val=True):
        divisor = jax.lax.optimization_barrier(_widened_bits(denominator, wide))
        quotient = _widened_bits(numerator, wide) / divisor
        magnitude = jnp.abs(quotient)
        below = magnitude < np.float64(2.0 ** -126)
        # Normal quotients held at zero here, so no conversion of one past the grid's range is read.
        units = jnp.rint(jnp.where(below, magnitude, 0.0) * np.float64(2.0 ** 149)).astype(jnp.uint32)
        sign = jnp.signbit(quotient).astype(jnp.uint32) << np.uint32(31)
        subnormal = jax.lax.bitcast_convert_type(units | sign, jnp.float32)
        return jnp.where(below, subnormal, quotient.astype(jnp.float32))


mlir.register_lowering(correctly_rounded_divide_p, mlir.lower_fun(_float64_quotient, multiple_results=False),
                       platform="cpu")


@functools.cache
def triton_lowerings() -> None:
    """Register `correctly_rounded_divide_p`'s Pallas Triton lowering lazily
    (`dew.nn.kernels.launches.pallas_call`, row 9794) so importing `precision` loads no Pallas Triton
    machinery."""
    from jax._src.pallas.triton import lowering as triton_lowering
    from jax.experimental.pallas import triton as pltriton

    def divided(numerator, denominator):
        numerator, denominator = jnp.broadcast_arrays(numerator, denominator)
        [quotient] = pltriton.elementwise_inline_asm(
            "div.rn.f32 $0, $1, $2;", args=[numerator, denominator], constraints="=r,r,r", pack=1,
            result_shape_dtypes=[jax.ShapeDtypeStruct(numerator.shape, numerator.dtype)])
        return quotient

    triton_lowering.register_lowering(correctly_rounded_divide_p)(
        triton_lowering.lower_fun(divided, multiple_results=False))


batching.defbroadcasting(correctly_rounded_divide_p)
register_entrywise(correctly_rounded_divide_p)
# It rounds the quotient to float32 whatever its operands' dtype: at a wider width it is the quotient.
UNROUNDED[correctly_rounded_divide_p] = jnp.divide


@contracted("test_the_precision_seams_hold_every_order")
def correctly_rounded_divide(numerator: jax.typing.ArrayLike, denominator: jax.typing.ArrayLike) -> jax.Array:
    """The correctly rounded fp32 quotient `numerator / denominator` (`software_divide`), IEEE
    division's on every backend, differentiable at every order, each of its derivatives' divisions
    correctly rounded too (`correctly_rounded_divide_p`)."""
    numerator, denominator = jnp.broadcast_arrays(jnp.asarray(numerator, jnp.float32),
                                                  jnp.asarray(denominator, jnp.float32))
    return correctly_rounded_divide_p.bind(numerator, denominator)


ROW_DIRECT = 2.0 ** -79
"""The least first quotient (`RN(a y)`) `row_quotient`'s direct path takes: its quotients at least 2^-80,
each of their remainders a nonzero multiple of at least 2^-126 (a quotient's last place at least 2^-103, a
total's at least 2^-23), so normal on a backend that flushes subnormals too."""

ROW_RAISE = 90
"""The power of two `row_quotient` raises a small quotient's numerator by (`raised_exactly`), exactly: a
quotient down to 2^-170 lands at least 2^-80 raised, its remainders normal (any smaller one lands on zero),
and a numerator under `ROW_DIRECT` times a total of at most 2^116 stays finite."""

ROW_HALF = 2.0 ** -60
"""Half the subnormal grid raised by `ROW_RAISE` (2^-150 2^90): a raised quotient this far from the grid
point it lands on lies halfway between two."""


def row_quotient(numerator: jax.Array, total: jax.Array, *, fma, reciprocal) -> jax.Array:
    """`numerator / total`, both fp32, `total` broadcastable to `numerator` (a row's total, its other axes
    one), IEEE division's bit for bit, from the row's reciprocal and fused multiply-adds: one division a row
    and an element's quotient in fmas and products, a kernel's finish where a division of each element is
    its register peak (an H100's attention forward at a head of 256, 245 live registers of 255; its stated
    division, `dew.algebra.derive.Reduction.quotient`). `reciprocal(total)` must be `RN(1 / total)`: a
    Mosaic kernel's `div.rn.f32` (its plain division lowers to `div.full.f32`, which is not), or
    `correctly_rounded_divide(1, total)` in JAX. `fma(x, y, z)` is `x y + z` rounded once (a kernel's
    `math.fma`). Its domain: a total of zero or in [1, 2^116], any numerator; operands of other dtypes
    their own division.

    With `y = RN(1/t)`, `q0 = RN(a y)` is within one and a half units of the quotient's last place, one
    correction by its remainder `RN(a - t q0)` makes it faithful, whose remainder an fma computes exactly,
    and Markstein's theorem (IA-64 and Elementary Functions, Theorem 8.10) makes the second correction
    `RN(q1 + r1 y)` the quotient rounded to nearest, while each remainder lies on fp32's grid (`ROW_DIRECT`).
    A smaller quotient is computed on its numerator raised by 2^90 from its bits (`raised_exactly`, a
    subnormal numerator's too), correctly rounded there with its exact remainder, and landed onto fp32's
    grid from its bits (`lowered_rounded`: a subnormal's grid, ties to even), a raised quotient lying
    exactly halfway between two grid points (`ROW_HALF`) moved to the farther only where its remainder says
    the true quotient lies past it: no step reads or makes a subnormal by fp32 arithmetic, so a backend
    that flushes them (XLA's CPU) computes it as an IEEE one does (`software_divide`'s concern, row 4023).
    A zero or NaN remainder (an exact quotient, an infinite numerator) leaves its quotient, so signed zeros
    and `inf / t` are IEEE's; a massless row's zero total gives `a / 0` and `0 / 0` from the numerator's
    bits (`stored_zero`)."""
    if numerator.dtype != jnp.float32 or total.dtype != jnp.float32:
        return numerator / total
    inverse = reciprocal(total)
    first = numerator * inverse
    direct = _row_corrected(numerator, first, total, inverse, fma)
    small = jnp.abs(first) < ROW_DIRECT
    # The small quotients' numerators alone raised, so no other element's overflows.
    raised = raised_exactly(jnp.where(small, numerator, jnp.zeros_like(numerator)), jnp.int32(ROW_RAISE))
    quotient = _row_corrected(raised, raised * inverse, total, inverse, fma)
    remainder = fma(-total, quotient, raised)
    landed = lowered_rounded(quotient, jnp.int32(ROW_RAISE))
    apart = quotient - raised_exactly(landed, jnp.int32(ROW_RAISE))
    farther = (jnp.abs(apart) == ROW_HALF) & (jnp.abs(remainder) > 0) & ((remainder > 0) == (apart > 0))
    settled = lowered_rounded(quotient + apart, jnp.int32(ROW_RAISE))
    # A massless row's zero total: IEEE's quotient from the numerator's bits, a signed infinity or NaN for
    # zero, which a flushing backend's product would make NaN of a subnormal numerator.
    infinite = jnp.copysign(jnp.float32(jnp.inf), numerator) * jnp.copysign(jnp.float32(1), total)
    massless = jnp.where(stored_zero(numerator) | jnp.isnan(numerator), jnp.float32(jnp.nan), infinite)
    quotient = jnp.where(small, jnp.where(farther, settled, landed), direct)
    return jnp.where(total == 0, massless, quotient)


def _row_corrected(numerator, first, total, inverse, fma):
    """`first` (`RN(a y)`) corrected twice by its remainder (`row_quotient`'s account): `RN(a / total)` where
    the remainders lie on fp32's grid; each correction skipped where its remainder is zero or NaN."""
    def step(quotient):
        remainder = fma(-total, quotient, numerator)
        return jnp.where(jnp.abs(remainder) > 0, fma(remainder, inverse, quotient), quotient)

    return step(step(first))


def _divide_transpose(cotangent, numerator, denominator):
    """The division's transpose in its numerator, the one operand it is linear in: the cotangent over the
    denominator."""
    if not ad.is_undefined_primal(numerator) or ad.is_undefined_primal(denominator):
        raise TypeError("a correctly rounded division is linear in its numerator alone")
    if type(cotangent) is ad.Zero:
        return [ad.Zero(numerator.aval), None]
    quotient = correctly_rounded_divide_p.bind(cotangent, denominator)
    # A numerator the division broadcast (a scalar's, or along a unit axis) takes the sum of the quotients
    # it was broadcast to, as a broadcast's transpose sums them (`sharding.unbroadcast`), in their dtype.
    from dew.nn.sharding import unbroadcast

    return [unbroadcast(quotient, numerator.aval.shape), None]


ad.defjvp2(correctly_rounded_divide_p,
           lambda tangent, quotient, numerator, denominator: correctly_rounded_divide(tangent, denominator),
           lambda tangent, quotient, numerator, denominator: -over_denominator(
               tangent, quotient, numerator, denominator))
ad.primitive_transposes[correctly_rounded_divide_p] = _divide_transpose


def _exactly_divided_lowering(ctx, numerator, denominator):
    """XLA's division of the broadcast operands, marked (`EXACTLY_DIVIDED`) for the compile that reads it."""
    (quotient,) = mlir.lower_fun(lambda n, d: jax.lax.div(*jnp.broadcast_arrays(n, d)),
                                 multiple_results=False)(ctx, numerator, denominator)
    quotient.owner.operation.attributes["mhlo.frontend_attributes"] = ir.DictAttr.get(
        {EXACTLY_DIVIDED: ir.StringAttr.get("true")})
    return [quotient]


exactly_divided_p.def_impl(functools.partial(dispatch.apply_primitive, exactly_divided_p))
exactly_divided_p.def_effectful_abstract_eval(jax.lax.div_p.abstract_eval)
mlir.register_lowering(exactly_divided_p, _exactly_divided_lowering)
batching.defbroadcasting(exactly_divided_p)
register_entrywise(exactly_divided_p)
UNROUNDED[exactly_divided_p] = jnp.divide


def divided_exactly(numerator: jax.typing.ArrayLike, denominator: jax.typing.ArrayLike) -> jax.Array:
    """`numerator / denominator` rounded to the nearest float by a CUDA GPU's own divider, as a CPU and the
    references Dew is held to divide (`exactly_divided_p`): a program holding one that Dew's compile point
    compiles (`compiling.targeted`) compiles with fp32 division rounded to nearest, every other division
    in it alike; a plain `jax.jit` or an eager call compiles as the process does, and any other backend
    gives the quotient its own division gives. A division by a constant XLA may still take as a product
    with its reciprocal (openxla/xla#51148), which `divided`'s does not."""
    dtype = jnp.result_type(numerator, denominator)
    dtype = dtype if jnp.issubdtype(dtype, jnp.inexact) else jnp.result_type(dtype, float)
    numerator, denominator = jnp.broadcast_arrays(jnp.asarray(numerator, dtype),
                                                  jnp.asarray(denominator, dtype))
    return exactly_divided_p.bind(numerator, denominator)


def _exactly_divided_transpose(cotangent, numerator, denominator):
    """The exact division's transpose in its numerator, the one operand it is linear in."""
    if not ad.is_undefined_primal(numerator) or ad.is_undefined_primal(denominator):
        raise TypeError("an exact division is linear in its numerator alone")
    if type(cotangent) is ad.Zero:
        return [ad.Zero(numerator.aval), None]
    from dew.nn.sharding import unbroadcast

    return [unbroadcast(exactly_divided_p.bind(cotangent, denominator), numerator.aval.shape), None]


def _exactly_divided_jvp(primals, tangents):
    """JAX's own division's tangent (`lax._div_jvp`), each of its divisions this one's: `(dn - q dd) / d`, one
    division both tangents share, so neither divides apart past the range their difference keeps, and no
    product of the quotient with a tangent the denominator has not divided first where one tangent is
    zero."""
    (numerator, denominator), (dn, dd) = primals, tangents
    quotient = exactly_divided_p.bind(numerator, denominator)
    if isinstance(dn, ad.Zero):
        return quotient, (ad_util.p2tz(quotient) if isinstance(dd, ad.Zero)
                          else quotient * -divided_exactly(dd, denominator))
    if isinstance(dd, ad.Zero):
        return quotient, divided_exactly(dn, denominator)
    return quotient, divided_exactly(dn - quotient * dd, denominator)


ad.primitive_jvps[exactly_divided_p] = _exactly_divided_jvp
ad.primitive_transposes[exactly_divided_p] = _exactly_divided_transpose


def divided(numerator, rate):
    """`numerator / rate` as a source written in PyTorch divides a state by a rate, or an array by a
    constant: IEEE division, whatever the backend's own division does (XLA takes a division by a
    constant as a product with its rounded reciprocal, on a CPU and an A100 alike, row 1402). A
    float32, bfloat16 or float16 quotient is `correctly_rounded_divide`'s of the operands widened to
    float32, rounded to its dtype, as PyTorch's float32 opmath gives it, under any compiler flags. A
    float64 one is the plain division."""
    numerator, rate = jnp.asarray(numerator), jnp.asarray(rate)
    dtype = jnp.result_type(numerator, rate)
    if not jnp.issubdtype(dtype, jnp.floating):
        return numerator / rate
    if dtype == jnp.float64:
        return numerator / rate
    return correctly_rounded_divide(numerator.astype(jnp.float32), rate.astype(jnp.float32)).astype(dtype)
