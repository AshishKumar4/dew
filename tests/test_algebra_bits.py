"""Bit-level forms (docs/design/algebra.md §7, theme T82): each checked-in form's traced program its decode,
each encode the reference cast on every fp32 word, each stored code's decode its format's value, and an NVFP4
tile's decoded values and an MXFP8 block's scale the ones their formats define."""

import functools
import itertools

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from arm_arithmetic import drawn_on_the_host
from low_precision_support import nvfp4_quantized, spread
from map_judge import sharded
from reference_error import ahead_arm, ran_here

from dew.nn.kernels import bits, formats

FORMS = {
    "nvfp4": lambda: bits.NVFP4_BFLOAT16_FORM,
    "encode-e4m3": lambda: bits.encode_form(bits.E4M3),
    "encode-e5m2": lambda: bits.encode_form(bits.E5M2),
    "encode-e2m1": lambda: bits.encode_form(bits.E2M1),
    "e4m3-scale": lambda: bits.E4M3_SCALE_FORM,
}
"""Forms whose steps take every instruction a form's PTX writes, an encode's among them."""


@pytest.mark.parametrize("name", FORMS)
def test_a_forms_traced_decode_is_its_decode(name):
    """The traced integer program decodes every drawn word into the reference registers."""
    form = FORMS[name]()
    words = np.random.default_rng(3733).integers(0, 1 << 32, size=4096, dtype=np.uint64)
    traced = ahead_arm(jax.jit(form.traced), f"{name}'s traced decode")(words.astype(np.uint32))
    for got, expected in zip(traced, form.decoded(words), strict=True):
        np.testing.assert_array_equal(np.asarray(got).astype(np.uint64), expected)


MINIFLOATS = {"e4m3": (bits.E4M3, ml_dtypes.float8_e4m3fn), "e5m2": (bits.E5M2, ml_dtypes.float8_e5m2),
              "e2m1": (bits.E2M1, ml_dtypes.float4_e2m1fn)}
"""Each encode's minifloat and ml_dtypes' type of it, the reference's."""

SLICES = 64
"""All 2^32 fp32 words, cut into this many slices of 2^26 a map task's unit."""


def reference_codes(words: np.ndarray, minifloat: bits.Minifloat, dtype) -> np.ndarray:
    """ml_dtypes' round-to-nearest-even cast of fp32 `words` saturated to the largest finite value, as uint8
    codes, a NaN the minifloat's NaN code with its sign (e2m1's its largest)."""
    x = words.view(np.float32)
    largest = np.uint32(minifloat.largest_float32).view(np.float32)
    codes = np.clip(x, -largest, largest).astype(dtype).view(np.uint8)
    codes &= np.uint8((1 << minifloat.width) - 1)
    nans = np.flatnonzero(np.isnan(x))
    nan = minifloat.largest if minifloat.nan is None else minifloat.nan
    codes[nans] = np.uint32(nan) | (words[nans] >> np.uint32(31)) << np.uint32(minifloat.width - 1)
    return codes


@functools.cache
def _encodes(name: str):
    """A slice of fp32 words through `name`'s encode and its instruction form in one compiled program."""
    minifloat, _ = MINIFLOATS[name]
    form = bits.encode_form(minifloat)

    @jax.jit
    def run(words):
        codes = bits.encoded(words, minifloat)
        (formed,) = form.traced(words)
        apart = formed != codes
        return codes.astype(jnp.uint8), jnp.any(apart), words[jnp.argmax(apart)]

    return run


@pytest.mark.shards(units=192, per_task=96)
def test_each_encode_is_the_reference_cast_on_every_fp32_word():
    """Both encoders for e4m3, e5m2 and e2m1 match the saturating reference cast on every
    one of the 2^32 fp32 words: a proof by exhaustion (row 4050)."""
    cases = list(itertools.product(MINIFLOATS, range(SLICES)))
    assert len(cases) == 192, "the shards mark counts each slice of each encode"

    def checked(start: int, stop: int) -> int:
        for name, index in cases[start:stop]:
            minifloat, dtype = MINIFLOATS[name]
            words = np.arange(1 << 26, dtype=np.uint32) + np.uint32(index << 26)
            codes, apart, first = _encodes(name)(words)
            assert not apart, (name, "form", hex(int(first)))
            got = np.asarray(codes)
            differ = np.flatnonzero(got != reference_codes(words, minifloat, dtype))
            assert differ.size == 0, (name, [(hex(int(words[i])), int(got[i])) for i in differ[:4]])
        return stop - start

    sharded("every fp32 word's encode", checked, len(cases))


def _host_words(codes: np.ndarray, dtype) -> np.ndarray:
    """ml_dtypes' value of each of `dtype`'s `codes` as its fp32 word, a NaN the quiet one of its code's
    sign."""
    with np.errstate(invalid="ignore"):
        words = codes.astype(np.uint8).view(dtype).astype(np.float32).view(np.uint32)
    nan = np.isnan(words.view(np.float32))
    words[nan] = np.uint32(0x7FC00000) | (codes[nan].astype(np.uint32) >> 7) << 31
    return words


def test_every_stored_code_decodes_to_its_formats_value():
    """Every code of each minifloat, every E4M3 byte as a block scale, every E2M1 code under each finite scale
    of an NVFP4 tile, and every E4M3 code under each E8M0 scale its products are normal at (in fp32 and
    bf16) decode to ml_dtypes' value bit for bit: a zero its sign, a NaN code the quiet NaN of its sign, the
    NaN scale a positive one's, a product past the largest an infinity."""
    for name, (minifloat, dtype) in MINIFLOATS.items():
        codes = np.arange(1 << minifloat.width, dtype=np.uint32)
        found = jax.jit(functools.partial(bits.decoded, minifloat=minifloat))(codes)
        np.testing.assert_array_equal(np.asarray(found).view(np.uint32), _host_words(codes, dtype),
                                      err_msg=name)
    every = np.arange(256, dtype=np.uint8)
    np.testing.assert_array_equal(np.asarray(jax.jit(bits.scales_decoded)(every)).view(np.uint32),
                                  _host_words(every, ml_dtypes.float8_e4m3fn), err_msg="a block scale")

    codes = np.arange(16, dtype=np.uint32)
    scales = every[every & 0x7F != 0x7F].view(ml_dtypes.float8_e4m3fn)
    words = bits.packed(np.tile(codes, (scales.size, 1)), bits.E2M1, np).T
    tile = np.asarray(jax.jit(bits.nvfp4_decoded)(words, scales[None]))
    exact = (codes.astype(np.uint8).view(ml_dtypes.float4_e2m1fn).astype(np.float32)[:, None]
             * scales.astype(np.float32) / np.float32(bits.NVFP4_OWED))
    np.testing.assert_array_equal(tile.view(np.uint16), exact.astype(ml_dtypes.bfloat16).view(np.uint16))

    # From E8M0's byte 10, 2^-117, at which E4M3's least code, 2^-9, is fp32's least normal.
    exponents = every[10:, None]
    stored = (np.tile(every, (len(exponents), 1)).view(ml_dtypes.float8_e4m3fn),
              np.repeat(exponents, 8, axis=1).view(ml_dtypes.float8_e8m0fnu))
    with np.errstate(invalid="ignore", over="ignore"):
        exact = np.ldexp(every.view(ml_dtypes.float8_e4m3fn).astype(np.float64),
                         exponents.astype(np.int32) - 127)
        landed = {dtype: exact.astype(dtype) for dtype in (np.float32, ml_dtypes.bfloat16)}
    special, unscaled = every & 0x7F == 0x7F, exponents[:, 0] == 0xFF
    for (dtype, expected), word, quiet in zip(landed.items(), (np.uint32, np.uint16), (0x7FC00000, 0x7FC0),
                                              strict=True):
        expected = expected.view(word)
        expected[:, special] = quiet | (every[special].astype(word) >> 7) << (word(0).nbytes * 8 - 1)
        expected[unscaled] = quiet
        found = jax.jit(lambda codes, scales, dtype=dtype: formats.MxFp8(codes, scales).decoded(dtype))(
            *stored)
        np.testing.assert_array_equal(np.asarray(found).view(word), expected, err_msg=str(np.dtype(dtype)))


def test_an_mxfp8_quantization_scales_each_block_by_its_largest_magnitudes_binade():
    """`MxFp8.quantized` of blocks whose largest magnitudes span fp32, both edges of a scale's binade among
    them: each scale byte its largest's binade less E4M3's, held to E8M0's range, the NaN byte where the
    largest is not finite; and each block's codes its values at that scale, rounded to even and saturated."""
    rng = np.random.default_rng(13164)
    edges = np.asarray([0, 1, 0x007FFFFF, 0x00800000, 0x047FFFFF, 0x04800000, 0x3F7FFFFF, 0x3F800000,
                        0x7F7FFFFF, 0x7F800000, 0x7FC00001], np.uint32)
    largest = np.concatenate([edges, rng.integers(0, 0x7F800000, 501, np.uint32)]).view(np.float32)
    finite = np.isfinite(largest)
    blocks = np.where(finite, largest, 0)[:, None] * rng.uniform(-1, 1, (largest.size, 32))
    blocks = blocks.astype(np.float32)
    blocks[:, 7] = largest
    held = jax.jit(formats.MxFp8.quantized)(blocks)

    exponent = np.clip(np.frexp(np.where(finite, largest, 0).astype(np.float64))[1] - 9, -127, 127)
    exponent[largest == 0] = -127
    np.testing.assert_array_equal(np.asarray(held.scales).view(np.uint8)[:, 0],
                                  np.where(finite, exponent + 127, 0xFF))
    # A block whose values below fp32's normals reach no code: a CPU reads them as zeros.
    normal = finite & ((largest >= 2.0 ** -100) | (largest == 0))
    scaled = np.ldexp(blocks[normal].astype(np.float64), -exponent[normal, None])
    np.testing.assert_array_equal(
        np.asarray(held.codes)[normal].astype(np.float32),
        np.clip(scaled, -448, 448).astype(ml_dtypes.float8_e4m3fn).astype(np.float32))


def _spread_tile() -> np.ndarray:
    """A tile whose values span six decades, a block of zeros among them."""
    rng = np.random.default_rng(4050)
    x = (rng.standard_normal((64, 8)) * 10.0 ** rng.integers(-3, 3, (64, 8))).astype(np.float32)
    x[16:32, 3] = 0
    return x


def _quantized_values() -> np.ndarray:
    """An NVFP4 tile's values with quotients on and beside e2m1's midpoints and e4m3's values."""
    # Drawn on the host: a GPU tier part's prepare computes nothing on its compile-only GPU (row 8617).
    drawn = drawn_on_the_host(lambda seed: np.asarray(spread(seed, (256, 64), 16), np.float32), 0)
    words, scales, tensor = ahead_arm(jax.jit(nvfp4_quantized), "an NVFP4 tile's values, quantized")(
        drawn)
    owed = np.float32(bits.NVFP4_OWED) * np.asarray(tensor)
    return np.asarray(ahead_arm(jax.jit(bits.nvfp4_decoded), "an NVFP4 tile's values, decoded")(
        np.asarray(words), np.asarray(scales)), np.float32) * owed


@pytest.mark.parametrize("tile", [_spread_tile, _quantized_values], ids=["spread", "quantized values"])
def test_an_nvfp4_quantized_tile_takes_each_blocks_least_scale_and_decodes_to_its_rounding(tile):
    """An NVFP4-quantized tile under the accurate forms takes its tensor scale and each block's least e4m3
    scale, and decodes to each value's e2m1 rounding exactly, every quotient IEEE division's (rows 4050,
    5456); the default forms divide as the backend does."""
    from dew.nn.kernels.generation import run_precision
    from dew.nn.numerics import Numerics

    x = tile()

    def quantized(x):
        with run_precision(Numerics(forms="accurate")):
            words, scales, tensor = nvfp4_quantized(x)
            return scales, tensor, bits.nvfp4_decoded(words, scales)

    # Every way run before any is judged (`ran_here`).
    found = [run(x) for run in ran_here(quantized, f"a tile quantized to NVFP4, {tile.__name__}")]
    for scales, tensor, decoded in found:
        _holds_its_least_scales_and_rounding(x, scales, tensor, decoded)


def _holds_its_least_scales_and_rounding(x, scales, tensor, decoded):
    """`x` quantized to NVFP4 (its block `scales`, its `tensor` scale and its `decoded` codes) as
    test_an_nvfp4_quantized_tile_takes_each_blocks_least_scale_and_decodes_to_its_rounding states it."""
    largest = np.float32(np.abs(x).max())
    np.testing.assert_array_equal(np.asarray(tensor), largest / np.float32(6 * 448))
    table = np.arange(0x7F, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    blocks = np.abs(x).reshape(x.shape[0] // 16, 16, x.shape[1]).max(axis=1)
    ratio = blocks / np.asarray(tensor) / np.float32(6)
    # The largest block's ratio is 448 up to its rounding, which may pass it: its scale is e4m3's largest.
    least = table[np.minimum(np.searchsorted(table, ratio), table.size - 1)]
    np.testing.assert_array_equal(np.asarray(scales, np.float32), least)
    each = np.repeat(least, 16, axis=0)
    quotient = np.where(each > 0, x / np.asarray(tensor) / np.where(each > 0, each, 1), 0).astype(np.float32)
    rounded = np.clip(quotient, -6, 6).astype(ml_dtypes.float4_e2m1fn).astype(np.float32)
    decoded = np.asarray(decoded, np.float32) * np.float32(bits.NVFP4_OWED)
    np.testing.assert_array_equal(decoded, rounded * np.repeat(least, 16, axis=0))
