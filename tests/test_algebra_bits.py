"""Bit-level forms (docs/design/algebra.md §7, theme T82): a format's decode declared as the placement of its
codes' fields, its cheapest instruction form found by the price-ordered search and proven on every word, and
the decoded registers read as the consumer reads them, values its format defines."""

import dataclasses
import functools
import itertools

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from arm_arithmetic import drawn_on_the_host
from low_precision_support import spread
from map_judge import sharded
from reference_error import ahead_arm, ran_here

from dew.algebra import bits

# E2M1 (OCP Microscaling Formats v1.0, §5.3.3): sign, two exponent bits of bias 1, one mantissa bit; a zero
# exponent is subnormal. Its eight magnitudes by code.
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _bfloat16(halves: np.ndarray) -> np.ndarray:
    """16-bit words read as bfloat16s, widened to float32."""
    return (halves.astype(np.uint32) << 16).view(np.float32)


def _nibbles(units=frozenset(bits.Unit)) -> bits.BitTransform:
    """A fixed 16-bit layout's transform, each byte's high nibble moved to its low one, its form issued on
    `units`."""
    placement = {4 + 8 * byte + bit: (0, 8 * byte + bit) for byte in range(2) for bit in range(4)}
    return dataclasses.replace(
        bits.BitTransform.placed("high-nibbles", 16, (0x0F0F,), placement, free=False), units=units)


ALU = frozenset({bits.Unit.ALU})
FORMS = {
    "nvfp4": lambda: bits.NVFP4_BFLOAT16_FORM,
    "nvfp4-alu": lambda: bits.synthesized(dataclasses.replace(bits.NVFP4_BFLOAT16, units=ALU), reach=6),
    "nibbles": lambda: bits.synthesized(_nibbles()),
    "nibbles-alu": lambda: bits.synthesized(_nibbles(ALU)),
    "encode-e4m3": lambda: bits.encode_form(bits.E4M3),
    "encode-e5m2": lambda: bits.encode_form(bits.E5M2),
    "encode-e2m1": lambda: bits.encode_form(bits.E2M1),
    "e4m3-scale": lambda: bits.E4M3_SCALE_FORM,
}
"""Forms whose steps together take every instruction a form's PTX writes (`BitForm.ptx_registers`): a
rotation, left and right shifts on either pipe, and a mask of one value and of two values' XOR; and an
encode's (every instruction that is not linear: logic of any table, three-way adds, minima, compares,
selects and shifts by a value)."""


@pytest.mark.parametrize("name", FORMS)
def test_a_forms_traced_decode_is_its_decode(name):
    """A form traced in JAX's integer operations (`BitForm.traced`, a kernel's portable path and its
    interpreter's) gives every register of every drawn stored word as the form's own decode does, under a
    jit."""
    form = FORMS[name]()
    words = np.random.default_rng(3733).integers(0, 1 << 32, size=4096, dtype=np.uint64)
    traced = ahead_arm(jax.jit(form.traced), f"{name}'s traced decode")(words.astype(np.uint32))
    for got, expected in zip(traced, form.decoded(words), strict=True):
        np.testing.assert_array_equal(np.asarray(got).astype(np.uint64), expected)


DECODED = (64, 16)
"""The stored words a test's kernel decodes."""


def _inlined(form: bits.BitForm, generation: str):
    """A Mosaic GPU kernel decoding `DECODED` stored words (uint32) through the form's PTX, every register in
    one inline block (`inline_forms.registers`, `BitForm.ptx_registers`), in `generation`'s family's register
    layout, as a packed GEMM's mainloop inlines it."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn.kernels.templates import bundles, inline_forms

    layout = bundles.of(generation, jnp.bfloat16).layout

    def body(words_ref, *out_refs):
        words = plgpu.layout_cast(words_ref[...], layout)
        for out_ref, register in zip(out_refs, inline_forms.registers(form, words, layout), strict=True):
            out_ref[...] = register

    return plgpu.kernel(body, out_type=(jax.ShapeDtypeStruct(DECODED, jnp.uint32),) * len(form.outputs),
                        num_threads=1, thread_name="wg")


@pytest.mark.parametrize("name", FORMS)
@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_forms_ptx_compiles_for_the_gpu(generation, name):
    """A form's PTX inlined in a Mosaic GPU kernel (`inline_forms.registers`, a compiled epilogue's packing,
    `gemm.quantized.encode_tile`), lowered and compiled by XLA for a compile-only GPU of `generation`
    (`tests/kernel_compile.py`): ptxas takes every instruction PTX writes for a form (`FORMS` take them all).
    What a form computes on a GPU is held where a kernel consumes it, never a unit test on a GPU (the owner's
    rule): the NVFP4 form in the packed GEMM's mainloop, decoded by `traced` compiled (row 3733), through
    tests/test_gpu_gemm.py's NVFP4 product cells (every order, sm80 and sm90) and its NVFP4 matrix (a
    training step with the matrix decoded in the mainloop, check 1)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import generation as generations

    with generations.assumed(generation):
        lowered_for(_inlined(FORMS[name](), generation), (jax.ShapeDtypeStruct(DECODED, jnp.uint32),),
                    generation).compile()


MINIFLOATS = {"e4m3": (bits.E4M3, ml_dtypes.float8_e4m3fn), "e5m2": (bits.E5M2, ml_dtypes.float8_e5m2),
              "e2m1": (bits.E2M1, ml_dtypes.float4_e2m1fn)}
"""Each encode's minifloat and ml_dtypes' type of it, the reference's."""

SLICES = 64
"""All 2^32 fp32 words, cut into this many slices of 2^26 a map task's unit."""


def reference_codes(words: np.ndarray, minifloat: bits.Minifloat, dtype) -> np.ndarray:
    """ml_dtypes' round-to-nearest-even cast of fp32 `words` (uint32 bits) saturated first to the largest
    finite value (the satfinite cvt's semantics), as uint8 codes, a minifloat's one byte; a NaN the
    minifloat's NaN code (whose payload ml_dtypes chooses otherwise: e5m2's quiet 0x7E) with its sign, e2m1's
    its largest, set where the words are NaNs alone (a slice of finite words holds none)."""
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
    """A slice of fp32 words (`SLICES`) through `name`'s encode and its instruction form as a kernel traces
    them (`bits.encoded`, `BitForm.traced`), one compiled program: each word's code, whether the form
    differs from the encode on any, and the first word it does on."""
    minifloat, _ = MINIFLOATS[name]
    form = bits.encode_form(minifloat)

    @jax.jit
    def run(words):
        codes = bits.encoded(words, minifloat)
        (formed,) = form.traced(words)
        apart = formed != codes
        return codes.astype(jnp.uint8), jnp.any(apart), words[jnp.argmax(apart)]

    return run


@pytest.mark.shards(units=192, per_task=32)
def test_each_encode_is_the_reference_cast_on_every_fp32_word():
    """Each of e4m3's, e5m2's and e2m1's encodes (`bits.encoded`) is ml_dtypes' round-to-nearest-even cast
    saturated to its largest finite value on every one of the 2^32 fp32 words, a NaN as its NaN code, and its
    instruction form (`bits.encode_form`) is the encode on every word: a proof by exhaustion (row 4050), of
    the encode and the form as a kernel traces them, each slice of words one compiled program's."""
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


def _spread_tile() -> np.ndarray:
    """A tile whose values span six decades, a block of zeros among them."""
    rng = np.random.default_rng(4050)
    x = (rng.standard_normal((64, 8)) * 10.0 ** rng.integers(-3, 3, (64, 8))).astype(np.float32)
    x[16:32, 3] = 0
    return x


def _quantized_values() -> np.ndarray:
    """An NVFP4 tile's values (each code times its block's scale and the tensor scale, rounded to fp32):
    quotients on and beside e2m1's midpoints and e4m3's values, where an inexact division lands across (XLA's
    took 186 of its 1024 scales a step and 2760 of its codes across a midpoint)."""
    # Drawn on the host: a GPU tier part's prepare computes nothing on its compile-only GPU (row 8617).
    drawn = drawn_on_the_host(lambda seed: np.asarray(spread(seed, (256, 64), 16), np.float32), 0)
    words, scales, tensor = ahead_arm(jax.jit(bits.nvfp4_quantized), "an NVFP4 tile's values, quantized")(
        drawn)
    owed = np.float32(bits.NVFP4_OWED) * np.asarray(tensor)
    return np.asarray(ahead_arm(jax.jit(bits.nvfp4_decoded), "an NVFP4 tile's values, decoded")(
        np.asarray(words), np.asarray(scales)), np.float32) * owed


@pytest.mark.parametrize("tile", [_spread_tile, _quantized_values], ids=["spread", "quantized values"])
def test_an_nvfp4_quantized_tile_takes_each_blocks_least_scale_and_decodes_to_its_rounding(tile):
    """An fp32 tile quantized to NVFP4 (`bits.nvfp4_quantized`): its tensor scale its largest magnitude over
    6 * 448, each block's scale the least e4m3 at or above the block's largest over it over 6 (at most
    e4m3's largest), and its decode (`nvfp4_decoded`, times `NVFP4_OWED`) each value over the tensor scale
    over its block's scale rounded to e2m1 times its block's scale, exactly, every quotient IEEE fp32
    division's as NumPy divides (row 4050; row 5456: an NVFP4 tile's own values, whose quotients land on
    the formats' boundaries, took codes and scales across them by XLA's inexact division)."""
    x = tile()

    def quantized(x):
        words, scales, tensor = bits.nvfp4_quantized(x)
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
