"""Fake quantizers of DeepSeek-V4.1's cache (arXiv 2609.19969, section 2.4.4).

Each rounds fp32 values the way the release's tilelang kernels store them
(inference/kernel.py at the revision tools/deepseek_v41_reference.py pins)
and passes the gradient straight through. The rounding is arithmetic on the
fp32 values and bits, never a bare `astype` round trip through a narrow
dtype: XLA GPU's default xla_allow_excess_precision deletes an
f32 -> f8 -> f32 convert pair under jit, and the quantization silently does
not happen. One cast rounds instead, `fp8_codes`' float32 E4M3 on CUDA, held
by an optimization barrier between its two converts, and witnessed bit for
bit against the arithmetic (row 14171).
"""

import re
from collections.abc import Callable

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from flax import linen as nn

from dew._devices import on_cuda
from dew.nn.derivatives import contracted, straight_through
from dew.nn.derived import tangents
from dew.nn.float_bits import bitwise, exact_power2, largest_magnitude, raw_fields
from dew.nn.precision import at_least_fp32, correctly_rounded_divide, widened

E2M1 = np.arange(16, dtype=np.uint8).view(ml_dtypes.float4_e2m1fn).astype(np.float32)
"""Each E2M1 code's value in code order (ml_dtypes' float4_e2m1fn): 0 to 6
by codes 0-7, then their negatives with the sign in bit 3, -0 included. The
FP4 codecs, these quantizers and the fixture generators all read it."""

E2M1_MIDPOINTS = (E2M1[:7] + E2M1[1:8]) / 2
"""The magnitudes halfway between neighbouring E2M1 values, 0.25 up to 5."""

E4M3_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
"""E4M3FN's largest finite value, 448, which a block's amax is scaled to."""

AMAX_FLOOR = 1e-4
"""`per_block_cast_to_fp8`'s `clamp(1e-4)` on a block's amax (DeepGEMM, deep_gemm/utils/math.py at
057ca596)."""

type Block = int | tuple[int, int]
"""The rows and columns one FP8 scale covers: DeepSeek's square `block`, or `(rows, cols)`, such as
`(1, cols)` for one scale a row of a `cols`-wide matrix (a frozen FP8 matrix's rows, `dew.quantization`)."""

E2M1_MAX = float(jnp.finfo(jnp.float4_e2m1fn).max)
"""E2M1's largest finite value, 6, which an FP4 block's amax is scaled to."""


def _power_of_two_ceil(value):
    """2 ** ceil(log2(value)) off the fp32 bits, as the kernels' fast_round_scale
    computes it (kernel.py:22-37), the power set by `float_bits.exact_power2`. Unclamped, unlike the
    host codecs' `ceil_to_ue8m0` rule (exponents 1 to 254): only past the normal range do they part, a
    zero giving 0.0 here (exact_power2's sentinel at 2 ** -127) and 2 ** -126 there, a value above 2 **
    127 inf here (its biased exponent 255) and 2 ** 127 there; an infinity inf and a NaN the bits
    0x80000000, -0.0 (`exact_power2` past the normal range)."""
    _, _, biased, fraction = raw_fields(value.astype(jnp.float32))
    exponent = biased.astype(jnp.int32) - 127 + (fraction != 0).astype(jnp.int32)
    return exact_power2(exponent, jnp.float32)


def _round(values, mantissa: int, lowest: int):
    """Round fp32 values to a float format of `mantissa` bits whose smallest
    normal exponent is `lowest`, ties to even, by arithmetic: the quantum is
    the power of two of the value's binade less the mantissa bits, floored
    at the subnormal spacing; a product by its reciprocal (a normal power of
    two too) is the exact quotient, with no division (row 14171), and
    `round` ties to the even multiple, the one whose last mantissa bit is 0."""
    biased = raw_fields(values.astype(jnp.float32))[2].astype(jnp.int32)
    exponent = jnp.maximum(biased - 127, lowest) - mantissa
    return jnp.round(values * exact_power2(-exponent, jnp.float32)) * exact_power2(exponent, jnp.float32)


def _round_e4m3fn(values):
    """Round fp32 values within +-448 to E4M3FN, ties to even (`_round`).
    Not `jax.lax.reduce_precision(x, 4, 3)`, which models IEEE-style e4m3
    with infinities and a largest finite 240, not the FN format whose
    largest finite is 448."""
    return _round(values, 3, -6)


def _e2m1(values):
    """Round fp32 values within +-6 to E2M1, ties to even (`_round`); IEEE-style
    e2m1 would stop at 3 where E2M1 reaches 6, so reduce_precision cannot."""
    return _round(values, 1, 0)


def e2m1_quotient(values, scale, *, encoded: bool = False):
    """Round a quotient under a positive E4M3 scale, either to its code or its value.
    A midpoint times the scale uses at most seven bits. A float32 input either equals
    it or divides to a value more than half a float32 ulp from the midpoint: a step
    in the input spans at least 1 / 1.875 ulps in the quotient. Comparing before the
    division therefore gives the same E2M1 rounding as a correctly rounded division."""
    magnitude = jnp.abs(values)

    def pick(first, end):
        if end == first + 1:
            return np.uint32(first) if encoded else E2M1[first]
        middle = (first + end) // 2
        cut = E2M1_MIDPOINTS[middle - 1] * scale
        below = magnitude <= cut if middle % 2 else magnitude < cut
        return jnp.where(below, pick(first, middle), pick(middle, end))

    rounded = pick(0, 8)
    if encoded:
        return rounded | (jnp.signbit(values).astype(jnp.uint32) << jnp.uint32(3))
    return jnp.copysign(rounded, values)


def _peak(axis, x):
    """`x`'s largest magnitude along `axis` by its words (`largest_magnitude`)."""
    return largest_magnitude(x, axis)


largest_peak = contracted("test_a_largest_peak_holds_the_float_maximums_derivative_at_every_order")(
    tangents.derived(_peak, "largest_peak", layout="rows", axes=lambda axis: axis, nondiff_argnums=(0,)))
"""`x`'s largest magnitude along `axis` (an int, a tuple of them, or None for every axis): its words'
(`float_bits.largest_magnitude`), exact at every width on every platform, a NaN above every magnitude
where XLA:CPU's YNNPACK float maximum drops one (row 14083), with the float maximum's derivative, the
engine's (`tools.algebra.tangent_cases`' `largest_peak`, row 14202): its tangent the moved maximum's, shared
among tied maxima as `jnp.max`'s. A block scale read
from it (`fp8_block_cast`'s, `kernels.bits.nvfp4_coded`'s tensor scale) keeps that scale's derivative,
where a word maximum's alone is zero."""


def fp8_block_scale(amax, *, power_of_two: bool = True, floor: float = AMAX_FLOOR):
    """A block's FP8 scale from its largest magnitude `amax` (act_quant, kernel.py:40-124): amax floored at
    `floor` over 448, or the power of two at or above it (its scale_fmt ue8m0); the one statement a
    separate pass (`fp8_scaled_blocks`) and a GEMM epilogue's (`quantized`, row 8547) read."""
    scale = jnp.maximum(amax, floor) * jnp.float32(1 / E4M3_MAX)
    return _power_of_two_ceil(scale) if power_of_two else scale


def fp8_scale_input(x):
    """Read magnitudes at storage width when each floating value has its own word."""
    if jnp.issubdtype(x.dtype, jnp.floating) and jnp.finfo(x.dtype).bits >= 8:
        return x
    return widened(x)


def _channel_blocks(x, block: int):
    """A scale covers `block` channels, even before a compressor has closed its first window.
    Inferring this axis from the total size is ambiguous when there are no entries."""
    return x.reshape(*x.shape[:-1], x.shape[-1] // block, block)


def fp8_scaled_blocks(x, block: int, *, power_of_two: bool = True, floor: float = AMAX_FLOOR,
                      agreed: Callable | None = None):
    """`x` in fp32 blocks of `block` channels and each block's scale (`fp8_block_scale`), resolving any
    Explicit `unreduced` partial sums before computing block scales (row 18766). `agreed`, where given, makes
    of these blocks' largest magnitudes `[..., blocks, 1]` those their scales are formed of (a block other
    devices hold channels of, `coded_rows.fp8_share`)."""
    from dew.nn.sharding import sums_taken

    x = sums_taken(x)
    wide = at_least_fp32(x.dtype)
    blocks = _channel_blocks(fp8_scale_input(x), block)

    def scales(local):
        peak = largest_magnitude(local, -1, keepdims=True)
        peak = peak if agreed is None else agreed(peak)
        return fp8_block_scale(peak.astype(wide), power_of_two=power_of_two, floor=floor)

    return blocks.astype(wide), bitwise(scales, blocks)


def fp8_codes(values, *, transposed: bool = False, stored: bool = False):
    """Saturate and round to E4M3FN. Return bytes for an MX operand or the rounded values
    at the input width. CUDA holds a narrow result across the conversion so excess precision
    cannot delete the rounding. Packing words helps the natural wide path only."""
    from dew.nn.sharding import sums_taken

    def quantize(local_values):
        clipped = jnp.clip(local_values, -E4M3_MAX, E4M3_MAX)
        dtype = jnp.float8_e4m3fn if stored else clipped.dtype

        def rounded(x):
            return _round_e4m3fn(x).astype(dtype)

        def converted(x):
            codes = x.astype(jnp.float8_e4m3fn)
            held = jax.lax.optimization_barrier(codes) if stored or transposed else _held_codes(codes)
            # A rounding has zero tangent. A straight-through estimate belongs to its caller.
            return jax.lax.stop_gradient(held.astype(dtype))

        if clipped.dtype != jnp.float32:
            return rounded(clipped)
        return jax.lax.platform_dependent(clipped, **on_cuda(converted), default=rounded)

    return bitwise(quantize, sums_taken(values))


def _held_codes(codes):
    """The natural layout's E4M3 codes through an optimization barrier (`fp8_codes`' CUDA branch),
    held four to a uint32 word, little-endian as a bitcast reads them back, where the last axis holds
    whole words, then read back by bitcasts: the fusion forming them writes words, which XLA's loop emitter
    takes four a thread as it takes codes, so each thread forms sixteen codes and stores sixteen bytes. Codes
    written as codes ran four a thread in 128-thread blocks, eight times the blocks of a bank's K-major
    codes' transposing fusion, the same arithmetic at 32 a thread, and slower (row 14171). A
    `bitcast_convert_type` to words XLA folds into a bitcast of the codes, the emitter's unchanged; the
    shifts and ors (`kernels.bits.packed`'s, the one packing of codes into words) keep the words its
    output."""
    from dew.nn.kernels.bits import E4M3, packed  # it imports this module's constants
    from dew.nn.sharding import explicit_spec, spec_partitions, sums_taken

    def pack(local_codes):
        shape = local_codes.shape
        placed = explicit_spec(local_codes)
        if (
            not shape
            or shape[-1] % E4M3.codes_per_word
            or (placed is not None and spec_partitions(placed.spec, len(shape))[-1] is not None)
        ):
            # A last axis of no whole words, or one an Explicit axis splits (its shards' words a reshape of
            # the split axis JAX may refuse to place, the head review of 38e98e841), as codes.
            return jax.lax.optimization_barrier(local_codes)
        held = jax.lax.optimization_barrier(
            packed(jax.lax.bitcast_convert_type(local_codes, jnp.uint8), E4M3)
        )
        return jax.lax.bitcast_convert_type(
            jax.lax.bitcast_convert_type(held, jnp.uint8).reshape(shape),
            jnp.float8_e4m3fn,
        )

    return bitwise(pack, sums_taken(codes))


def fp4_codes(values):
    """`values` (fp32, a block over its scale) rounded to E2M1, ties to even, clamped to +-6: an FP4
    block's codes (`fp4_rounded`'s under a power-of-two scale, before its scale)."""
    from dew.nn.sharding import sums_taken

    return bitwise(lambda local: _e2m1(jnp.clip(local, -E2M1_MAX, E2M1_MAX)), sums_taken(values))


def fp8_rounded(x, blocks, scale):
    """`x` as E4M3 of its `blocks` over their `scale` (`fp8_scaled_blocks`), clamped to +-448, times the
    scale."""
    return straight_through(x, (fp8_codes(blocks / scale) * scale).reshape(x.shape))


FP8_ROWS = re.compile(r"fp8(?:_([1-9]\d*))?(_ue8m0)?")
"""The formats of rows rounded to E4M3 at scales of their own (`fp8_rows`): 'fp8' at one a row, 'fp8_128' at
one for each 128 channels, either with '_ue8m0' for scales that are powers of two."""


def fp8_row_format(block: int | None, *, power_of_two: bool) -> str:
    """The format (`FP8_ROWS`) of a scale for each `block` channels of a row, one a row where None."""
    return "fp8" + ("" if block is None else f"_{block}") + ("_ue8m0" if power_of_two else "")


def fp8_row_blocks(form: str, depth: int) -> tuple[int, bool]:
    """How many channels of a `depth`-deep row share a scale in the format `form` (`FP8_ROWS`), and whether
    the scales are powers of two."""
    held = FP8_ROWS.fullmatch(form)
    assert held is not None, f"{form} is a format of FP8 rows"
    return depth if held[1] is None else min(int(held[1]), depth), held[2] is not None


def fp8_rows_fit_bf16(form: str) -> bool:
    """Whether rows rounded to `form` (`FP8_ROWS`) are bf16 numbers: E4M3's four significant bits under a
    power of two are, and under an fp32 scale fill fp32's."""
    _, power = fp8_row_blocks(form, 1)
    return power


def fp8_rows(x, block: int, *, power_of_two: bool, floor: float = AMAX_FLOOR,
             agreed: Callable | None = None):
    """`x` `[..., depth]` rounded to E4M3 at a scale for each `block` channels, a row's last block the
    channels left: its codes' values `[..., depth]` and the scales `[..., blocks]`, in at least fp32, whose
    products are the rounded values: the inputs an FP8 release rounds as its model runs (DeepSeek's
    `act_quant`, vLLM's `per_token_group_quant_fp8`), a block's largest magnitude at least `floor`. It has
    no derivative of its own (`coded_rows.coded_rows`)."""
    depth = x.shape[-1]
    short = -depth % block
    whole = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, short)]) if short else x
    blocks, scales = fp8_scaled_blocks(whole, block, power_of_two=power_of_two, floor=floor, agreed=agreed)
    return fp8_codes(blocks / scales).reshape(whole.shape)[..., :depth], scales[..., 0]


def fp4_scaled_blocks(x, block: int, e4m3_scale: bool):
    """`x` in blocks of `block` channels at its width, fp32 at least (a float64 truth's float64), and each
    block's scale (fp4_act_quant, kernel.py:127-204): with `e4m3_scale` the E4M3 of amax / 6 with amax
    floored at 6 * 2**-9 (the compressed KV), else the ceiling power of two of amax / 6 with amax floored
    at 6 * 2**-126 (the indexer), resolving Explicit `unreduced` partial sums first (row 18766)."""
    from dew.nn.sharding import sums_taken

    x = sums_taken(x)
    wide = at_least_fp32(x.dtype)
    blocks = _channel_blocks(x.astype(wide), block)
    amax = largest_magnitude(blocks, -1, keepdims=True)
    if e4m3_scale:
        # the kernel's cast saturates at E4M3's 448 (cvt.rn.satfinite)
        floored = jnp.maximum(amax, E2M1_MAX * 2 ** -9)
        # amax / 6 rounded to fp32 (a float64 truth's float64 quotient rounded once to fp32), then to E4M3.
        quotient = (floored / jnp.asarray(E2M1_MAX, wide)).astype(jnp.float32).astype(wide)
        return blocks, _round_e4m3fn(jnp.minimum(quotient, E4M3_MAX))
    return blocks, _power_of_two_ceil(jnp.maximum(amax, E2M1_MAX * 2 ** -126) * jnp.float32(1 / E2M1_MAX))


def fp4_rounded(x, blocks, scale, e4m3_scale: bool):
    """`x` as E2M1 of its `blocks` over their `scale` (`fp4_scaled_blocks`), clamped to +-6, times the
    scale: an E4M3 scale compared against (`e2m1_quotient`), a power of two divided by exactly."""
    rounded = e2m1_quotient(blocks, scale) if e4m3_scale else fp4_codes(blocks / scale)
    return straight_through(x, (rounded * scale).reshape(x.shape))


class FakeQuantizing(nn.Module):
    """A layer whose activations round through the fake quantizers as its own
    methods, so a caller sees and can stand in for each rounding through
    `nn.intercept_methods`, as `tools/deepseek_v41_numerics.py` does to replay
    a float64 twin's roundings in the given run. Each rounding reads its
    blocks and their scales from a method of their own (`fp8_scaled_blocks`,
    `fp4_scaled_blocks`), so a caller reads what a forward rounded, and how
    near a rounding's boundary it was, through `capture_intermediates`."""

    def fp8_scaled_blocks(self, x, block: int):
        return fp8_scaled_blocks(x, block)

    def fp8(self, x, block: int):
        return fp8_rounded(x, *self.fp8_scaled_blocks(x, block))

    def fp4_scaled_blocks(self, x, block: int, e4m3_scale: bool):
        return fp4_scaled_blocks(x, block, e4m3_scale)

    def fp4(self, x, block: int, e4m3_scale: bool):
        return fp4_rounded(x, *self.fp4_scaled_blocks(x, block, e4m3_scale), e4m3_scale)


def block_sides(block: Block) -> tuple[int, int]:
    """`block` as its rows and columns, refused unless both are positive ints."""
    rows, cols = (block, block) if isinstance(block, int) else block
    if type(rows) is not int or type(cols) is not int or rows < 1 or cols < 1:
        raise ValueError(f"a block covers a positive number of rows and columns, got {block!r}")
    return rows, cols


def fp8_blocks_on_host(weight, block: Block, *, rounded=np.asarray) -> tuple[np.ndarray, np.ndarray]:
    """DeepGEMM's `per_block_cast_to_fp8` on the host: `weight`, a finite [rows, cols] matrix in any float
    dtype on any device (a host float32 copy of it, exact), cast to float8_e4m3fn blocks of `block` and the
    float32 scales that invert them, each block's scale rounded by `rounded` (a ue8m0 checkpoint's rounds
    it up to a power of two, `dew.interop.codecs.quantize_fp8_blocks`). A matrix that is not finite is
    refused by name: E4M3FN encodes no infinity, and one carries its whole block's scale away with it."""
    values = np.asarray(weight, np.float32)
    if values.ndim != 2:
        raise ValueError(f"block-scaled quantization takes a [rows, cols] weight, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(
            f"a {values.shape} weight holds {int(np.count_nonzero(~np.isfinite(values)))} value(s) that are "
            f"not finite; E4M3FN encodes no infinity, and one of them carries its whole block's scale away "
            f"with it")
    rows, cols = block_sides(block)
    codes, scale_inv = _cast_blocks(values, rows, cols, xp=np, divide=np.divide, rounded=rounded,
                                    coded=np.asarray, peak=lambda axis, x: np.max(np.abs(x), axis=axis))
    # A contiguous copy: sliced off the padding, the codes are a view whose buffer a writer taking it would
    # read as the padded rows.
    return np.ascontiguousarray(codes), scale_inv


def e8m0_on_host(exponents):
    """The float32 scale `2 ** (b - 127)` of each E8M0 exponent byte `b` (uint8 or float8_e8m0fnu), exact down
    to byte 0's subnormal `2 ** -127`, and NaN for byte 255."""
    return exponents.view(ml_dtypes.float8_e8m0fnu).astype(np.float32)


def mxfp8_on_host(codes, exponents):
    """MXFP8 `codes` `[..., n]` float8_e4m3fn under their blocks' E8M0 bytes `[..., n / 32]` in float32, which
    keeps every representable product exact: E4M3's least code under byte 0 is `2 ** -136`, below bfloat16's
    subnormals, and NumPy keeps float32 subnormals where XLA's CPU may flush them. A source's load and a
    packed bank's export both read a bank's values here (`dew.interop.codecs`,
    `dew.quantization.PackedDecode`), so a value left as loaded is its code's bit for bit, a NaN's among
    them."""
    scales = e8m0_on_host(exponents)
    values = codes.astype(np.float32).reshape(*scales.shape, codes.shape[-1] // scales.shape[-1])
    return (values * scales[..., None]).reshape(codes.shape)


def fp8_block_cast(x, block: Block) -> tuple[jax.Array, jax.Array]:
    """`fp8_blocks_on_host`' cast in a traced program, on a matrix where it computes, to the same bytes: a
    frozen FP8 product's activation rows (`dew.quantization`). No value is refused and no scale rounded to
    ue8m0 here."""
    rows, cols = block_sides(block)
    # XLA divides through a reciprocal; the cast's two divisions round as IEEE's do. The codes round to
    # E4M3 by `fp8_codes` (arithmetic, or on CUDA its barred convert, bit for bit the same), which the cast
    # then holds exactly: XLA GPU's default excess precision deletes a bare f32 -> E4M3 -> f32 convert pair,
    # and XLA:CPU converts a hoisted small loop's narrow floats through float16, rounding twice.
    return _cast_blocks(jnp.asarray(x, jnp.float32), rows, cols, xp=jnp, divide=correctly_rounded_divide,
                        rounded=jnp.asarray, coded=fp8_codes, peak=largest_peak)


def _cast_blocks(values, rows: int, cols: int, *, xp, divide, rounded, coded, peak):
    """The FP8 block cast of a float32 `values` matrix under `xp`, NumPy or jax.numpy, dividing by `divide`,
    rounding each block's scale by `rounded` and each value over it to E4M3 by `coded` before the cast:
    `per_block_cast_to_fp8`'s rule, its 1e-4 amax floor `AMAX_FLOOR`. Each block's maximum is `peak(axis,
    tiles)`'s: on the host NumPy's float one, which keeps a NaN; traced, `largest_peak`, which keeps it on
    every backend and declares the float maximum's derivative, which the scale keeps (row 14202)."""
    height, width = values.shape
    padded = xp.pad(values, ((0, -height % rows), (0, -width % cols)))
    tiles = padded.reshape(padded.shape[0] // rows, rows, padded.shape[1] // cols, cols)
    amax = xp.maximum(peak((1, 3), tiles), xp.float32(AMAX_FLOOR))
    scale_inv = rounded(divide(amax, xp.float32(E4M3_MAX)))
    # One reciprocal per block, as the reference takes it.
    codes = coded(tiles * divide(xp.float32(1.0), scale_inv)[:, None, :, None]).astype(
        ml_dtypes.float8_e4m3fn)
    return codes.reshape(padded.shape)[:height, :width], scale_inv
