"""Read and write the quantized formats checkpoints ship their weights in.

`source_quantization` reads a config's `quantization_config` into one codec
and refuses every other format by name. A codec knows which tensors of a
checkpoint are the parts of one quantized weight, decodes them one tensor
at a time, in float32 or straight into the dtype the load keeps them in
(`SourceQuantization.dequantize`), and encodes dense weights back into those
parts for `Pretrained.save`:

- DeepSeek's block-scaled FP8 (`quant_method: fp8`; V3, V3.2 and the
  finegrained FP8 of Qwen3 and MiniMax): `<m>.weight` in float8_e4m3fn
  beside `<m>.weight_scale_inv`, one float32 scale per block of the
  configured rows and columns, square or not.
- MiMo-V2.6's storage of that config under `store_dtype: mxfp4`: FP8 blocks,
  the fused qkv in runs over the key heads, and routed experts as MXFP4,
  `<m>.weight` beside `<m>.weight_scale`.
- DeepSeek-V4's storage of that config, which also declares `expert_dtype`:
  `<m>.weight` beside `<m>.scale`, an E8M0 exponent (a float32 power of two
  in the Base releases) per block of an FP8 Linear, per 32 values of a V4.1
  engram table's row, and per 32 inputs of an FP4 routed expert.
- GPT OSS's MXFP4 (`quant_method: mxfp4`): `<stem>_blocks` and `<stem>_scales`.
- compressed-tensors' `mxfp4-pack-quantized`: `<m>.weight_packed` beside
  `<m>.weight_scale`.
- AutoAWQ's gemm packing (`quant_method: awq`) and GPTQ (`quant_method:
  gptq`): int32-packed codes with fp16 scales and packed zeros per group,
  which save back against the source's own scales and zeros.
- compressed-tensors' other formats (`COMPRESSED_TENSORS_FORMATS`): integer
  and FP8 codes under the one weights scheme a config declares, and
  `nvfp4-pack-quantized`, E2M1 codes in groups of 16 whose dynamic local
  input scales the checkpoint Qwix provider computes.
- ModelOpt (`quant_method: modelopt`): one algorithm for every quantized
  layer, or the MIXED_PRECISION table that gives each layer its own, each
  NVFP4 with its stored input multipliers, W4A16_NVFP4 or FP8
  (`MODELOPT_ALGOS`).

MLX's affine groups, which declare no `quant_method`, are refused by their
shape, and any other `quant_method` by its name.

Every FP4 format here packs E2M1 codes two to a byte, the even element in
the low nibble, bit 3 the sign. The MX formats put 32 consecutive inputs
under one E8M0 exponent byte b meaning 2 ** (b - 127), the element that
`decode_e2m1` and `encode_e2m1` read and write; NVFP4 puts 16 under an E4M3
scale over one float32 global scale. The formats differ in where the
bytes sit, in the rule that picks a group's exponent, and in where a value
halfway between two E2M1 values goes.

The arithmetic is NumPy's on a host copy. XLA on CPU reads and writes
float32 subnormals as zero, and these formats keep them: an MXFP4 group of
2 ** -127 weights encodes to the 0.5 code at the 2 ** -126 scale and
decodes back to 2 ** -127, which the same code under jax.numpy returns as
zeros (measured, jax 0.11 CPU, scale bytes 0 and 1). The one cast a traced
program also runs is the FP8 block cast (`dew.nn.fake_quant.fp8_block_cast`), on a frozen FP8
product's activation rows, whose 1e-4 amax floor keeps every scale normal.
"""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from functools import cache, partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, overload

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from numpy.typing import ArrayLike, DTypeLike

from dew import _records
from dew.interop import unread
from dew.interop.safetensors_io import LazyTensors, tensor_specs
from dew.interop.unread import Stored, Unread
from dew.interop.weights import across, checkpoint_array, checkpoint_dtype
from dew.nn.backbones.layer_names import as_held
from dew.nn.fake_quant import (
    E2M1,
    E2M1_MAX,
    E2M1_MIDPOINTS,
    E4M3_MAX,
    Block,
    block_sides,
    e8m0_on_host,
    fp8_blocks_on_host,
    mxfp8_on_host,
)

if TYPE_CHECKING:
    from dew.nn.kernels.formats import PackedBank

# --------------------------------------------------------------------------
# E2M1 codes under E8M0 exponents, shared by every FP4 format
# --------------------------------------------------------------------------

GROUP = 32
"""Inputs that share one E8M0 exponent in every MX format: 16 packed bytes."""

_E2M1_BYTES = np.stack((E2M1[np.arange(256) & 15], E2M1[np.arange(256) >> 4]), axis=-1)
"""The two values each packed byte holds, low nibble first (`E2M1`)."""

_CODE_DTYPES = (np.dtype(np.uint8), np.dtype(np.int8))
"""Packed E2M1 pairs: U8 in GPT OSS and compressed-tensors, I8 in DeepSeek-V4."""

_E8M0_DTYPES = (np.dtype(np.uint8), np.dtype(ml_dtypes.float8_e8m0fnu))
"""An E8M0 exponent's byte: raw in GPT OSS and Inkling 2, typed in DeepSeek-V4."""


def _bytes(array: ArrayLike, dtypes: tuple[np.dtype, ...]) -> Stored:
    """`array`'s bytes as uint8, if it is stored in one of `dtypes`."""
    values = unread.held(array)
    if values.dtype not in dtypes:
        raise ValueError(f"expected bytes stored as one of {[dtype.name for dtype in dtypes]}, "
                         f"got {values.dtype}")
    return values.view(np.uint8)


@overload
def e8m0_scales(exponents: np.ndarray) -> np.ndarray: ...
@overload
def e8m0_scales(exponents: Stored) -> Stored: ...
def e8m0_scales(exponents: Stored) -> Stored:
    """The float32 scale 2 ** (b - 127) of each E8M0 exponent byte b,
    uint8 or float8_e8m0fnu: exact down to byte 0's subnormal 2 ** -127,
    and NaN for byte 255, as float8_e8m0fnu reads."""
    return e8m0_on_host(_bytes(exponents, _E8M0_DTYPES))


def _block_scales(stored: Stored) -> Stored:
    """FP8 blocks' float32 scales as their source stores them: E8M0 exponent bytes, raw or typed
    (`_E8M0_DTYPES`), each its power of two (`e8m0_scales`), and a float its own value; any other integer
    states neither and is refused. A load that decodes the blocks (`dequantize_fp8_blocks`) and one that
    serves them packed (`_e8m0_bytes`) both read a scale by it."""
    if stored.dtype in _E8M0_DTYPES:
        return e8m0_scales(stored)
    if not jnp.issubdtype(stored.dtype, jnp.floating):
        raise ValueError("FP8 blocks scale by a float or by an E8M0 exponent's byte (uint8 or "
                         f"float8_e8m0fnu), got {stored.dtype}")
    return stored.astype(np.float32)


def _e8m0_bytes(stored: Stored, codes: Stored | None = None) -> Stored | None:
    """The E8M0 exponent bytes (uint8) of FP8 blocks' scales as their source stores them, each one's power of
    two the scale `_block_scales` reads, bit for bit (or exponent byte 0 where a 0.0 float scale scales an
    all-zero block of `codes`, decoding to exact 0.0); None where a float scale is no such power. A load that
    reads no values takes a float scale to be one."""
    if stored.dtype in _E8M0_DTYPES:
        return _bytes(stored, _E8M0_DTYPES)
    scales = _block_scales(stored.read() if isinstance(stored, unread.Ranged) else stored)
    if not unread.valued(scales):
        return Unread(scales.shape, np.uint8)
    words = scales.view(np.uint32)
    exponents = (words >> 23).astype(np.uint8)
    exact = e8m0_scales(exponents).view(np.uint32) == words
    if exact.all():
        return exponents
    if codes is not None and np.all(exact | (words == 0)):
        # Only zero-scale groups need their codes to decide. Both signs
        # of E4M3 zero stay zero under the smallest E8M0 scale.
        if isinstance(codes, unread.Ranged):
            codes = codes.read()
        if unread.valued(codes):
            zeros = codes.view(np.uint8).reshape(*scales.shape, GROUP)[~exact]
            if not (zeros & 0x7f).any():
                return exponents
    return None


def decode_e2m1(packed: Stored, exponents: Stored) -> Stored:
    """Packed codes [..., n / 2] under exponent bytes [..., n / 32] to float32 [..., n].

    Element i is E2M1[code i] * 2 ** (exponents[i // 32] - 127), a product
    float32 holds exactly, down to 2 ** -128 at byte 0; code 8 is -0.0.
    Codes arrive as uint8 or int8, exponents as uint8 or float8_e8m0fnu.
    """
    codes, scales = _bytes(packed, _CODE_DTYPES), e8m0_scales(exponents)
    if codes.shape[:-1] != scales.shape[:-1] or codes.shape[-1] != scales.shape[-1] * (GROUP // 2):
        raise ValueError(f"packed E2M1 codes [..., n / 2] take E8M0 exponents [..., n / {GROUP}], "
                         f"got {codes.shape} and {scales.shape}")
    values = unread.lookup(_E2M1_BYTES, codes).reshape(*scales.shape, GROUP)
    values *= scales[..., None]
    return values.reshape(*codes.shape[:-1], 2 * codes.shape[-1])


def encode_e2m1(quotients: np.ndarray, *, ties: Literal['even', 'away']) -> np.ndarray:
    """Values already over their group's scale, [..., n], to packed codes [..., n / 2].

    Each rounds to the nearest E2M1 value and saturates at +-6, and a
    negative that rounds to zero keeps its sign (code 8). A value halfway
    between two E2M1 values goes to the even code under 'even', the IEEE
    rounding of ml_dtypes' float4_e2m1fn cast (which has no infinity and
    saturates, measured, ml_dtypes 0.6), and to the larger magnitude under
    'away'. The even element goes in the low nibble. Float64 quotients round
    as they are, against E2M1's midpoints in float64, once: no float32 cast
    first, which can land a quotient just off a midpoint on it.
    """
    if ties == 'even' and quotients.dtype == np.float64:
        magnitudes = np.minimum(np.abs(quotients), E2M1_MAX)
        codes = np.zeros(magnitudes.shape, np.uint8)
        for lower, midpoint in enumerate(np.asarray(E2M1_MIDPOINTS, np.float64)):
            # Past the midpoint the upper code; on it the even of the two, the upper where the lower is odd.
            codes += (magnitudes > midpoint) | ((magnitudes == midpoint) & bool(lower % 2))
        codes |= np.signbit(quotients).astype(np.uint8) << 3
    elif ties == 'even':
        codes = quotients.astype(ml_dtypes.float4_e2m1fn).view(np.uint8)
    else:
        magnitudes = np.searchsorted(E2M1_MIDPOINTS, np.abs(quotients), side='right')
        codes = magnitudes.astype(np.uint8) | (np.signbit(quotients).astype(np.uint8) << 3)
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def _float_groups(weight: ArrayLike, what: str, dtype: DTypeLike | None = None) -> np.ndarray:
    """A float weight, cast to `dtype` if given, as C-ordered [..., groups, 32]
    along its last axis, so the codes and exponents derived from it are
    C-ordered too; refused unless every value is finite in that dtype."""
    values = np.asarray(weight)
    # jnp's dtype lattice counts ml_dtypes' bfloat16 as floating; NumPy's does not.
    if not jnp.issubdtype(values.dtype, jnp.floating):
        raise ValueError(f"{what} encodes float weights, got {values.dtype}")
    if values.ndim < 1 or values.shape[-1] % GROUP:
        raise ValueError(f"{what} takes a weight whose input axis is a multiple of the "
                         f"{GROUP}-value group, got {values.shape}")
    values = np.ascontiguousarray(values, dtype)
    if not np.isfinite(values).all():
        raise ValueError(f"{what} holds no infinite or NaN weight: E2M1 encodes neither, and its "
                         "group would take the reserved E8M0 NaN scale 0xff")
    return values.reshape(*values.shape[:-1], values.shape[-1] // GROUP, GROUP)


# --------------------------------------------------------------------------
# GPT OSS: quant_method mxfp4, <stem>_blocks and <stem>_scales
# --------------------------------------------------------------------------

def _mxfp4_arrays(blocks: ArrayLike, scales: ArrayLike) -> tuple[Stored, Stored]:
    blocks, scales = unread.held(blocks), unread.held(scales)
    if blocks.ndim != 4 or blocks.shape[-1] != GROUP // 2 or blocks.shape[:-1] != scales.shape:
        raise ValueError("MXFP4 blocks must be [expert, output, group, 16] with one scale per group")
    return blocks, scales


_EXACT_E2M1 = {np.dtype(np.float32): np.uint32, np.dtype(ml_dtypes.bfloat16): np.uint16}
"""The dtypes that hold every E2M1 value times every E8M0 scale exactly, the subnormal 2 ** -128 included,
each with the unsigned integer of its width its decoded words are copied as."""


@cache
def _scaled_e2m1(dtype: np.dtype) -> np.ndarray:
    """Each exponent byte's scale times the two values each code byte holds, `[256 * 256, 2]` words of
    `dtype` (`_EXACT_E2M1`), row `exponent * 256 + code`: a group decodes by one lookup, no multiply."""
    # The largest scales times 6 pass float32's range, infinite as `decode_e2m1` decodes them too.
    with np.errstate(over="ignore"):
        products = _E2M1_BYTES[None] * e8m0_scales(np.arange(256, dtype=np.uint8))[:, None, None]
    return products.astype(dtype).view(_EXACT_E2M1[dtype]).reshape(256 * 256, 2)


def dequantize_mxfp4(blocks: ArrayLike, scales: ArrayLike, dtype: DTypeLike = np.float32) -> Stored:
    """Packed [expert, output, group, 16] blocks and E8M0 scales to [expert, input, output] in `dtype`.

    transformers' `convert_moe_packed_tensors`: the low nibble precedes the
    high nibble, and every value is exact in the bf16 it decodes to. Each
    expert decodes on its own by one lookup of each group's scaled values
    (`_scaled_e2m1`), straight into `dtype` where it holds every value
    (`_EXACT_E2M1`), else in float32 and rounded once as a cast does, and is
    laid out transposed into one contiguous array: no float32 copy of the
    whole weight, no multiply, nor a strided cast of it.
    """
    blocks, scales = _mxfp4_arrays(blocks, scales)
    codes = _bytes(blocks, _CODE_DTYPES)
    exponents = _bytes(scales, _E8M0_DTYPES)
    kept = np.dtype(dtype)
    if not (unread.valued(codes) and unread.valued(exponents)):
        # Of a load without its weights: the decoded weight's shape and dtype.
        experts, outputs, groups, _ = codes.shape
        return Unread((experts, groups * GROUP, outputs), kept)
    work = kept if kept in _EXACT_E2M1 else np.dtype(np.float32)
    table = _scaled_e2m1(work)
    experts, outputs, groups, _ = codes.shape
    decoded = np.empty((experts, groups * GROUP, outputs), kept)
    words = decoded.view(_EXACT_E2M1[work]) if work == kept else None
    for expert in range(experts):
        rows = (exponents[expert].astype(np.intp)[..., None] << 8) | codes[expert]
        values = np.take(table, rows, axis=0).reshape(outputs, groups * GROUP).T
        if words is not None:
            words[expert] = values
        else:
            decoded[expert] = values.view(work)
    return decoded


E4M3_POWERS = (-9, 8)
"""The powers of two float8_e4m3fn holds exactly, its least subnormal's to the largest below 448."""


def _magnitudes(codes: Stored) -> Stored:
    """Whether each group of packed E2M1 codes `[..., group, 16]` holds a code of nonzero magnitude: one
    whose group's scale it is read under. A group of zeros, signed or not (codes 0 and 8), is its zeros
    under any scale."""
    return (((codes & 7) != 0) | (((codes >> 4) & 7) != 0)).any(-1)


def mxfp4_tensor_powers(blocks: ArrayLike, scales: ArrayLike) -> np.ndarray | None:
    """Each expert's power of two `k` (`[expert]` int32) that takes an MXFP4 bank's E8M0 group powers into
    E4M3's (`E4M3_POWERS`), so the bank is NVFP4's parts exactly (`mxfp4_as_nvfp4`): a group's power less
    `k`, its E4M3 block scale, twice. Every byte is its power `b - 127`, the 0x00 byte's 2**-127 among
    them (`e8m0_scales`), but the powers bounding `k` are of the groups holding a code of nonzero
    magnitude (`_magnitudes`): a group of zeros, signed or not, is its zeros under any block scale, an
    all-zero group's 0x00 byte (`quantize_mxfp4`) its encoder's choice. None where an expert's bounding
    powers spread past E4M3's 17, its `2**k` passes float32's normal range or a group's scale is the NaN
    byte 0xff, or the load reads no values: such a bank stays dequantized (`dequantize_mxfp4`), which holds
    every value it holds."""
    blocks, scales = unread.held(blocks), unread.held(scales)
    stored = _bytes(scales, _E8M0_DTYPES)
    if (not (unread.valued(stored) and unread.valued(blocks)) or stored.ndim != 3
            or (stored == 255).any()):
        return None
    held = _magnitudes(_bytes(blocks, _CODE_DTYPES))
    exponents = stored.astype(np.int32) - 127
    low, high = E4M3_POWERS
    any_held = held.any(axis=(1, 2))
    top = np.where(any_held, np.where(held, exponents, np.iinfo(np.int32).min).max(axis=(1, 2)), high)
    bottom = np.where(any_held, np.where(held, exponents, np.iinfo(np.int32).max).min(axis=(1, 2)), high)
    power = top - high
    if ((top - bottom) > high - low).any() or (power < -126).any() or (power > 127).any():
        return None
    return power.astype(np.int32)


def mxfp4_as_nvfp4(blocks: ArrayLike, scales: ArrayLike, powers: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Packed MXFP4 [expert, output, group, 16] blocks and their E8M0 scales, of experts whose tensor powers
    are `powers` (`mxfp4_tensor_powers`), as NVFP4's parts, exactly and with no value decoded: each code's
    E2M1 nibble `[expert, input, output]` uint8 (sign bit 3, as stored), each sixteen inputs' E4M3 block
    scale `[expert, input / 16, output]` (its group's power less its expert's) and each expert's float32
    tensor scale `2**k` `[expert]`, which `dew.nn.kernels.formats.NvFp4.of` packs: every value its code times
    its block's scale times its expert's, the MXFP4 value, the 0x00 byte's group's at 2**-127 as any
    other's; a group of zeros, signed or not, under E4M3's largest power, which holds its zeros as they
    are. A slice of a bank's experts reads its own (a placement's shard)."""
    blocks, scales = _mxfp4_arrays(blocks, scales)
    codes = _bytes(blocks, _CODE_DTYPES)
    stored = _bytes(scales, _E8M0_DTYPES)
    experts, outputs, groups, _ = codes.shape
    nibbles = np.stack([codes & 15, codes >> 4], axis=-1).reshape(experts, outputs, groups * GROUP)
    local = np.where(_magnitudes(codes), stored.astype(np.int32) - 127 - powers[:, None, None],
                     E4M3_POWERS[1])
    block = np.ldexp(np.float32(1), local).astype(ml_dtypes.float8_e4m3fn).swapaxes(1, 2)
    return (np.ascontiguousarray(nibbles.swapaxes(1, 2)), np.repeat(block, GROUP // 16, axis=1),
            np.ldexp(np.float32(1), powers).astype(np.float32))


def quantize_mxfp4(weight: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """[expert, input, output] weights to packed [expert, output, group, 16] blocks and E8M0 scales.

    The released encoder: transformers 5.16.1's `quantize_to_mxfp4`
    (integrations/mxfp4.py:231-234) runs `downcast_to_mxfp_torch` of
    kernels-community/gpt-oss-triton-kernels (numerics_details/mxfp.py at
    v1, 0f351046) on the weight rounded to bf16. A group's scale is its
    largest magnitude over 6 rounded up to a power of two on the float32
    bits (an all-zero group takes the 0x00 byte), and each value over that
    scale rounds to the nearest E2M1 value, ties away from zero: the kernel
    adds one to the magnitude's exponent and two leading mantissa bits and
    halves the sum (mxfp.py:220). The round-up keeps every scaled value at
    or under 6, so the saturation never acts. The scale rule is spelled out
    because no cast performs it: float8_e8m0fnu rounds to nearest and sends
    0 to the NaN byte 0xff.
    """
    values = np.asarray(weight)
    if values.ndim != 3:
        raise ValueError(f"MXFP4 takes an [expert, input, output] weight, got {values.shape}")
    groups = _float_groups(values.swapaxes(1, 2), "MXFP4", ml_dtypes.bfloat16).astype(np.float32)
    bits = (np.abs(groups).max(-1) / np.float32(E2M1_MAX)).view(np.uint32)
    exponents = ((bits + np.uint32(0x007fffff)) >> 23).astype(np.uint8)
    codes = encode_e2m1(groups / e8m0_scales(exponents)[..., None], ties='away')
    return codes.reshape(*exponents.shape, GROUP // 2), exponents



type DecodedRows = Callable[[int, int], Stored]
"""A weight's decoded rows `[start:stop]` along its first axis, as its format's `decode` gives them, read from
its stored tensors' own rows: an expert's, or a matrix's output row's."""


@dataclass(frozen=True)
class PackedWeight:
    """A stored weight a load serves as its codes (`SourceQuantization.as_packed`): the `shape` it decodes to,
    which a load's layout binds; `bank`, which makes its packed matrix or bank from the stored tensors on the
    host, none of its values decoded, or its shapes alone (`jax.ShapeDtypeStruct`) where the load reads no
    values; and its decoded `rows`, which an alias check reads a row at a time where the load reads values
    (`dew.interop.unread.Sliced`)."""

    shape: tuple[int, ...]
    bank: Callable[[], PackedBank]
    rows: DecodedRows
    requires_stack: bool = False
    """An individual projection served in this format only as a member of a routed expert bank."""
    unread_scales: bool = False
    """Packing depends on values the header has not determined."""


def _paired_bank(pairs: Stored, scales: Stored, scale: Stored, *, signed_zeros: bool) -> PackedBank:
    """`NvFp4.of` a weight stored `[..., out, in / 2]` uint8, its E2M1 codes two a byte with the even input's
    in the low nibble, under its float8_e4m3fn block scales `[..., out, in / 16]` and its tensor scale; code
    8 is read as code 0 without `signed_zeros`. Its shapes alone where the load reads no values."""
    from dew.nn.kernels.formats import NvFp4

    *leading, outputs, held = pairs.shape
    if not (unread.valued(pairs) and unread.valued(scales) and unread.valued(scale)):
        spec = jax.ShapeDtypeStruct
        return jax.eval_shape(NvFp4.of, spec((*leading, 2 * held, outputs), np.uint8),
                              spec((*leading, held // 8, outputs), ml_dtypes.float8_e4m3fn),
                              spec(scale.shape, np.float32))
    codes = np.stack([pairs & 15, pairs >> 4], axis=-1).reshape(*leading, outputs, 2 * held)
    if not signed_zeros:
        codes = np.where(codes == 8, np.uint8(0), codes)
    # Transposed views: the packing gathers the codes and lays the scales back out itself (`NvFp4.of`).
    return NvFp4.of(np.swapaxes(codes, -1, -2), np.swapaxes(scales, -1, -2), scale)


def _mxfp8_bank(codes: Stored, exponents: Stored) -> PackedBank:
    """The `MxFp8Bank` whose planes are a source's stored `codes` and `exponents`, neither copied; their
    shapes alone where the load reads no values."""
    from dew.nn.kernels.formats import MxFp8Bank

    scales = exponents.view(ml_dtypes.float8_e8m0fnu)
    if unread.valued(codes) and unread.valued(scales):
        return MxFp8Bank(codes, scales)
    return jax.eval_shape(MxFp8Bank, jax.ShapeDtypeStruct(codes.shape, codes.dtype),
                          jax.ShapeDtypeStruct(scales.shape, scales.dtype))


def _mxfp8_weight(name: str, codes: Stored, exponents: Stored, rows: DecodedRows, *,
                  unread_scales: bool = False) -> PackedWeight:
    """An MXFP8 weight stored `[..., out, in]` float8_e4m3fn under `[..., out, in / 32]` E8M0 bytes, decoded
    by `rows`, as `formats.MxFp8Bank` holds it: K-major, its planes the stored tensors (`_mxfp8_bank`)."""
    if (codes.dtype != ml_dtypes.float8_e4m3fn or codes.shape[-1] % GROUP
            or exponents.shape != (*codes.shape[:-1], codes.shape[-1] // GROUP)):
        raise ValueError(f"{name} is MXFP8, F8_E4M3 values under one exponent per {GROUP}, got {codes.dtype} "
                         f"{codes.shape} under {exponents.shape}")
    return PackedWeight(tuple(codes.shape), partial(_mxfp8_bank, codes, exponents), rows,
                        requires_stack=codes.ndim == 2, unread_scales=unread_scales)


@dataclass(frozen=True)
class SourceQuantization:
    """One quantized storage format: which tensors of a checkpoint hold one
    weight, how that weight decodes and how a dense weight encodes back.

    `names` finds the weights a checkpoint ships quantized, refusing a pair
    that has lost a part; take it before `dequantize`, after which nothing
    says which tensors arrived quantized. `partners(name)` are the stored
    tensors that hold `name` besides a tensor of that name itself.
    `decode(tensors, name)` is its value in float32 and `encode(name,
    weight)` the stored tensors it writes back. `scale_dtype` reads the
    dtype a source stored its scales in where the format leaves that to the
    checkpoint (DeepSeek-V4), for `source_quantization` to write back.
    `grid(name)` names the partners an integer format encodes against rather
    than recomputes (AWQ's and GPTQ's scales and zeros): the loader keeps
    them, and `source_quantization(..., grid=)` hands them back to `encode`.
    ModelOpt also retains original packed words there: its author reader
    maps code 8 to +0, so only those words preserve the source's signed-zero
    code for a byte-exact untrained export.
    """

    names: Callable[[Mapping[str, Stored]], tuple[str, ...]]
    partners: Callable[[str], tuple[str, ...]]
    decode: Callable[[Mapping[str, Stored], str], Stored]
    encode: Callable[[str, np.ndarray], dict[str, np.ndarray]]
    scale_dtype: Callable[[Mapping[str, Stored]], str | None] = lambda tensors: None
    grid: Callable[[str], tuple[str, ...]] = lambda name: ()
    input_scale_dtype: Literal['unrounded', 'float8_e4m3fn'] | None = None
    input_format: Literal['compressed-tensors', 'modelopt'] = 'compressed-tensors'
    input_suffix: Literal['.input_global_scale', '.input_scale'] = '.input_global_scale'
    input_kind: Callable[[str], Literal['nvfp4', 'fp8', 'none']] = lambda name: 'nvfp4'
    decode_kept: Callable[[Mapping[str, Stored], str, str], Stored] | None = None
    """A weight decoded straight into the dtype `param_dtype` keeps it in, for a format that decodes
    faster so than in float32 and rounds alike; None decodes in float32 and casts (`kept`)."""
    as_packed: Callable[[Mapping[str, Stored], str], PackedWeight | str] = (
        lambda tensors, name: "its codec packs none of its weights")
    """A weight as a load serves it packed (`PackedWeight`; `Pretrained.load`'s `packed_weights`,
    `dew.interop.quantized_loads.packed_banks`, its one reader): an NVFP4 matrix of any depth
    (`dew.nn.kernels.formats.NvFp4` holds one of no whole stages to the next in zeros) or an MXFP8 bank
    (`MxFp8Bank`); else why the weight stays dense, decoded as the format states it, read from its stored
    shape before any of its values. The one statement of a format's packing."""

    def tensor_names(self, tensors: Mapping[str, Stored], *,
                     names: tuple[str, ...] | None = None) -> tuple[str, ...]:
        """The names left once every quantized weight (`names`, the format's `names` of `tensors`, which a
        caller that holds them hands over) is decoded."""
        names = self.names(tensors) if names is None else names
        stored = {partner for name in names for partner in self.partners(name)}
        return (tuple(name for name in tensors if name not in stored)
                + tuple(name for name in names if name not in tensors))

    def read(self, tensors: Mapping[str, Stored], quantized: Collection[str], name: str) -> Stored:
        """One original tensor, a weight of `quantized` (`names`) decoded in
        float32 on demand and any other as stored, so alias checks never build
        a float32 copy of the checkpoint. Membership is `names`' alone: a mixed
        format's partners are defined only for the weights it quantizes."""
        return self.decode(tensors, name) if name in quantized else tensors[name]

    def kept(self, tensors: Mapping[str, Stored], name: str, param_dtype: str) -> Stored:
        """A weight in the dtype `param_dtype` keeps it in: decoded straight into it where the format does
        (`decode_kept`), else in float32 and cast."""
        if self.decode_kept is None:
            return checkpoint_array(self.decode(tensors, name), param_dtype)
        return self.decode_kept(tensors, name, param_dtype)

    def dequantize(self, tensors: Mapping[str, Stored], *, names: tuple[str, ...] | None = None,
                   param_dtype: str = "float32") -> dict[str, Stored]:
        """Each quantized weight (`names`, the format's `names` of `tensors`, which a caller that holds them
        hands over) in the dtype `param_dtype` keeps it in (`kept`), its parts dropped, under `AUTO` in the
        dtype the format decodes to (MXFP4's bf16). `read` and `decode` give a weight's float32 value; this
        gives its storage. Every other tensor passes through unchanged."""
        out = dict(tensors)
        names = self.names(tensors) if names is None else names
        quantized = frozenset(names)
        for name in names:
            out[name] = self.kept(tensors, name, param_dtype)
            for partner in self.partners(name):
                # An optional part (compressed-tensors' act-order index) may be absent.
                out.pop(partner, None)
        # Each format finds its weights by their scales, so a weight that lost its
        # scale would load its codes as values; a dense weight is never stored so.
        lost = [name for name, tensor in out.items() if name not in quantized and _encoded(name, tensor)]
        if lost:
            raise ValueError(f"{', '.join(lost)} arrive encoded and the checkpoint holds no scale for them")
        return out

    def requantize(self, tensors: Mapping[str, np.ndarray], names: Iterable[str],
                   stored: Mapping[str, jax.ShapeDtypeStruct], *,
                   inputs: Mapping[str, np.ndarray] | None = None) -> LazyTensors[np.ndarray]:
        """Write each of `names` back in the format, for the names a source
        shipped quantized (`names`), as the tensors `stored` states it stored
        them (their headers' shapes and dtypes, `Pretrained.quantized_specs`),
        encoded from the values an export's leaves hold where it sends them in
        another dtype (`as_held`). Every other tensor passes through as itself.
        A part already among the tensors is refused, since the encoding would
        overwrite it.

        The table is lazy (`LazyTensors`): a weight is encoded when the first of
        its stored tensors is read and its group held until each of them has been
        read, a later read encoding it again, so a writer that reads in the
        table's order holds one weight's group beside its shard, not the encoded
        model; any tensor reads as often as asked, from any thread. A weight none
        of whose tensors its source stored is refused at once, and an encoding
        whose tensors are not the ones the source stored, a weight whose geometry
        changed among them, as it is read."""
        specs = dict(tensor_specs(tensors))
        groups: dict[str, str] = {}
        parts: dict[str, tuple[str, ...]] = {}
        for name in names:
            taken = [partner for partner in self.partners(name) if partner in specs]
            if taken:
                raise ValueError(f"{', '.join(taken)} is already among the tensors to write, so "
                                 f"quantizing {name} would overwrite it")
            parts[name] = tuple(part for part in (name, *self.partners(name)) if part in stored)
            if not parts[name]:
                raise ValueError(f"{name} was stored quantized and its source's tensors for it are unknown, "
                                 "so it cannot be written back in their format")
            specs.pop(name)
            for part in parts[name]:
                specs[part], groups[part] = stored[part], name
        held: dict[str, tuple[dict[str, np.ndarray], set[str]]] = {}
        lock = threading.Lock()

        def encoded(name: str) -> dict[str, np.ndarray]:
            with as_held():
                weight = np.asarray(tensors[name])
            written = self.encode(name, weight)
            if inputs is not None:
                # The weight grid is fixed, but the model may have recalibrated its inputs.
                for part in parts[name]:
                    if part in inputs:
                        written[part] = inputs[part]
            if set(written) != set(parts[name]) or any(
                    (np.shape(written[part]), np.dtype(written[part].dtype))
                    != (tuple(specs[part].shape), np.dtype(specs[part].dtype)) for part in parts[name]):
                raise ValueError(f"{name} encodes to tensors other than the ones its source stored "
                                 f"({list(parts[name])}), so it is not written back in their format")
            return written

        def build(part: str) -> np.ndarray:
            name = groups.get(part)
            if name is None:
                return tensors[part]
            with lock:
                if name not in held:
                    held[name] = (encoded(name), set(parts[name]))
                group, unread = held[name]
                unread.discard(part)
                if not unread:
                    del held[name]
                return group[part]

        return LazyTensors(specs, build)


def _encoded(name: str, tensor: Stored) -> bool:
    """Whether `tensor` holds codes rather than values: an FP8 array, or an
    integer `weight`."""
    dtype = np.dtype(tensor.dtype)
    return dtype.name.startswith("float8") or (name.endswith("weight") and np.issubdtype(dtype, np.integer))


def _paired(tensors: Mapping[str, Stored], suffixes: tuple[str, ...], weight: str) -> tuple[str, ...]:
    """The weights stored as `<stem><suffix>` parts, `<stem><weight>` each, sorted.
    Half a pair is refused: the checkpoint has lost a weight."""
    stems = sorted({name.removesuffix(suffix) for name in tensors
                    for suffix in suffixes if name.endswith(suffix)})
    for stem in stems:
        for suffix in suffixes:
            if stem + suffix not in tensors:
                raise ValueError(
                    f"{stem}{weight} arrives quantized and the checkpoint holds no {stem}{suffix}"
                )
    return tuple(stem + weight for stem in stems)


MXFP4_SUFFIXES = ('_blocks', '_scales')
"""GPT OSS's `<stem>_blocks` and `<stem>_scales`."""

def _mxfp4_bank(blocks: Stored, scales: Stored, powers: np.ndarray) -> PackedBank:
    """`NvFp4.of` an MXFP4 bank's NVFP4 parts (`mxfp4_as_nvfp4`)."""
    from dew.nn.kernels.formats import NvFp4

    return NvFp4.of(*mxfp4_as_nvfp4(blocks, scales, powers))


def _mxfp4_as_packed(tensors: Mapping[str, Stored], name: str) -> PackedWeight | str:
    """An MXFP4 expert bank served as NVFP4 where nonzero groups fit one tensor
    scale. A header-only load assumes a bank fits unless it asks the source for
    the powers that decide this (`unread.Ranged`) or resumes a saved layout."""
    blocks, scales = (unread.held(tensors[name + suffix]) for suffix in MXFP4_SUFFIXES)
    if len(blocks.shape) != 4:
        return "it holds no experts"
    experts, outputs, groups, _ = blocks.shape
    shape = (experts, groups * GROUP, outputs)

    def rows(start: int, stop: int) -> Stored:
        return dequantize_mxfp4(blocks[start:stop], scales[start:stop])
    if not (unread.valued(blocks) and unread.valued(scales)):
        def shaped() -> PackedBank:
            from dew.nn.kernels.formats import NvFp4

            return jax.eval_shape(
                NvFp4.of,
                jax.ShapeDtypeStruct(shape, np.uint8),
                jax.ShapeDtypeStruct((experts, groups * GROUP // 16, outputs), ml_dtypes.float8_e4m3fn),
                jax.ShapeDtypeStruct((experts,), np.float32),
            )

        # The exponent plane alone can prove that every subset of
        # nonzero groups fits. Otherwise the codes decide which powers
        # count, so a full read decides admission after it sees them.
        held = scales.read() if isinstance(scales, unread.Ranged) else scales
        if not unread.valued(held):
            return PackedWeight(shape, shaped, rows, unread_scales=True)
        powers = np.asarray(_bytes(held, _E8M0_DTYPES), dtype=np.int32) - 127
        low, high = E4M3_POWERS
        if (powers == 128).any():
            return "a group holds the E8M0 NaN scale"
        if not ((np.ptp(powers, axis=(1, 2)) <= high - low).all() and (powers >= high - 126).all()):
            if not isinstance(blocks, unread.Ranged):
                return PackedWeight(shape, shaped, rows, unread_scales=True)
            if mxfp4_tensor_powers(blocks.read(), held) is None:
                return "its experts' group powers span past one tensor scale's reach"
        return PackedWeight(shape, shaped, rows)
    powers = mxfp4_tensor_powers(blocks, scales)
    if powers is None:
        return "its experts' group powers span past one tensor scale's reach"
    return PackedWeight(shape, partial(_mxfp4_bank, blocks, scales, powers), rows)


MXFP4 = SourceQuantization(
    lambda tensors: _paired(tensors, MXFP4_SUFFIXES, ''),
    lambda name: tuple(name + suffix for suffix in MXFP4_SUFFIXES),
    lambda tensors, name: dequantize_mxfp4(*(tensors[name + suffix] for suffix in MXFP4_SUFFIXES)),
    lambda name, weight: dict(zip((name + suffix for suffix in MXFP4_SUFFIXES), quantize_mxfp4(weight),
                                  strict=True)),
    # Kept in the bf16 the blocks decode to where `param_dtype` keeps a weight's own (`AUTO`), as
    # transformers holds it.
    decode_kept=lambda tensors, name, param_dtype: dequantize_mxfp4(
        tensors[name + MXFP4_SUFFIXES[0]], tensors[name + MXFP4_SUFFIXES[1]],
        checkpoint_dtype(np.dtype(ml_dtypes.bfloat16), param_dtype)),
    as_packed=_mxfp4_as_packed)
"""GPT OSS's MXFP4 (`quant_method: mxfp4`), [E, in, out] weights under their stems."""


# --------------------------------------------------------------------------
# compressed-tensors: mxfp4-pack-quantized, <m>.weight_packed and <m>.weight_scale
# --------------------------------------------------------------------------

PACKED_MXFP4_WEIGHTS = {'num_bits': 4, 'type': 'float', 'strategy': 'group', 'group_size': GROUP,
                        'symmetric': True, 'dynamic': False, 'scale_dtype': 'torch.uint8',
                        'actorder': None, 'block_structure': None, 'zp_dtype': None}
"""compressed-tensors' MXFP4 weight scheme (`QuantizationArgs` of the one config
group moonshotai/Kimi-K3 declares at f831ab6): the fields that change what the
codes mean, each with the one value the packed layout below reads."""

PACKED_SUFFIXES = ('.weight_packed', '.weight_scale')
"""compressed-tensors' `mxfp4-pack-quantized` pair beside a Linear's module name."""


def _config_groups(quantization: Mapping[str, object]) -> Mapping[str, object]:
    """A compressed-tensors config's weight groups, refused unless its weights
    are stored compressed and its KV cache is not quantized."""
    if quantization.get('quantization_status', 'compressed') != 'compressed':
        raise ValueError("compressed-tensors quantization_status must be 'compressed'")
    if quantization.get('kv_cache_scheme') is not None:
        raise ValueError("compressed-tensors kv_cache_scheme quantizes the cache, which this loader "
                         "does not; load a checkpoint without a kv_cache_scheme")
    groups = quantization.get('config_groups')
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("compressed-tensors config_groups must name the quantized weights")
    return groups


def packed_mxfp4_format(quantization: Mapping[str, object]) -> None:
    """Refuse a compressed-tensors config whose tensors are not MXFP4 packed weights.

    Weights alone are quantized, as groups of 32 inputs under one E8M0
    exponent; activations and the KV cache stay in the compute dtype.
    """
    for name, group in _config_groups(quantization).items():
        group = _records.record(group, f'config_groups.{name}')
        if group.get('format', 'mxfp4-pack-quantized') != 'mxfp4-pack-quantized':
            raise ValueError(f"config_groups.{name}.format must be mxfp4-pack-quantized")
        for side in ('input_activations', 'output_activations'):
            if group.get(side) is not None:
                raise ValueError(
                    f"config_groups.{name}.{side} quantizes activations, which this loader does not"
                )
        weights = _records.record(group.get('weights'), f'config_groups.{name}.weights')
        wrong = sorted(key for key, value in PACKED_MXFP4_WEIGHTS.items() if weights.get(key, value) != value)
        if wrong:
            raise ValueError(f"config_groups.{name}.weights {wrong} differ from MXFP4's "
                             f"{ {key: PACKED_MXFP4_WEIGHTS[key] for key in wrong} }")


def quantize_packed_mxfp4(weight: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """[..., output, input] weights to compressed-tensors' packed codes
    [..., output, input / 2] and E8M0 exponent bytes [..., output, input / 32].

    compressed-tensors 0.17.1's own encoder, `calculate_qparams` then
    `MXFP4PackedCompressor.compress`, computed as the library computes it,
    in the weight's dtype, per group of 32 inputs:

    - the largest magnitude rounds to a power of two on its bits
      (`round_to_power_2` adds a quarter of the exponent step to the pattern,
      2 ** 21 in float32, and keeps the exponent: up from a mantissa
      fraction of 0.75, down below it);
    - the byte is 127 + log2 of that power - 2, floor(log2 6)
      (`generate_mx_scales`), clamped to [0, 255], so an all-zero group,
      whose log2 is -inf, takes byte 0;
    - the scale is 2 ** (byte - 127) in the weight's dtype. Where that
      underflows to zero, as the smallest groups' scales do in float16,
      the library puts the eps of a uint8 scale dtype, 1, and writes 127;
    - each weight over the scale, plus the symmetric zero point the
      quantization lifecycle keeps until compression, saturates at 6 and
      rounds to the nearest E2M1 value, ties to even. The zero point makes
      a -0.0 quotient code 0; a negative quotient that rounds to zero keeps
      code 8.
    """
    groups = _float_groups(weight, "compressed-tensors MXFP4")
    largest = np.abs(groups).max(-1)
    mantissa = ml_dtypes.finfo(largest.dtype).nmant
    unsigned = np.dtype(f'u{largest.dtype.itemsize}')
    bits = largest.view(unsigned) + unsigned.type(1 << (mantissa - 2))
    power = (bits & ~unsigned.type((1 << mantissa) - 1)).view(largest.dtype)
    if not np.isfinite(power).all():
        raise ValueError("compressed-tensors MXFP4 rounds a group's largest magnitude up to the "
                         "power of two past its dtype's range, whose E8M0 byte is the reserved NaN 0xff")
    with np.errstate(divide='ignore'):
        exponents = np.clip(127 + np.floor(np.log2(power.astype(np.float64))) - 2, 0, 255).astype(np.uint8)
    scales = e8m0_scales(exponents).astype(groups.dtype)
    underflow = scales == 0
    scales[underflow], exponents[underflow] = 1, 127
    codes = encode_e2m1(groups / scales[..., None] + groups.dtype.type(0), ties='even')
    return codes.reshape(*groups.shape[:-2], groups.shape[-2] * GROUP // 2), exponents


def _packed_names(tensors: Mapping[str, Stored]) -> tuple[str, ...]:
    """The `<module>.weight` names shipped as a compressed-tensors pair; a
    pair beside a dense weight of the same name is refused too."""
    names = _paired(tensors, PACKED_SUFFIXES, '.weight')
    dense = [name for name in names if name in tensors]
    if dense:
        raise ValueError(f"{dense} arrive both dense and MXFP4 packed")
    return names


def _partners(name: str, suffixes: tuple[str, ...] = PACKED_SUFFIXES) -> tuple[str, ...]:
    """The parts `<m>` with each of `suffixes` that store a packed `<m>.weight` (`_paired`'s inverse)."""
    return tuple(name.removesuffix('.weight') + suffix for suffix in suffixes)


def _decode_packed(tensors: Mapping[str, Stored], name: str) -> Stored:
    """A packed Linear's weight, FP32 `[output, input]`."""
    packed, scales = (tensors[partner] for partner in _partners(name))
    if (packed.dtype != np.uint8 or scales.dtype != np.uint8 or packed.ndim != 2
            or packed.shape[1] % (GROUP // 2)
            or scales.shape != (packed.shape[0], packed.shape[1] // (GROUP // 2))):
        raise ValueError(
            f"{name} packs U8 [output, input / 2] codes beside U8 [output, input / {GROUP}] scales, "
            f"got {packed.dtype} {packed.shape} and {scales.dtype} {scales.shape}")
    return decode_e2m1(packed, scales)


def _encode_packed(name: str, weight: np.ndarray) -> dict[str, np.ndarray]:
    if weight.ndim != 2:
        raise ValueError(f"{name} packs a Linear's [output, input] weight, got {weight.shape}")
    return dict(zip(_partners(name), quantize_packed_mxfp4(weight), strict=True))


PACKED_MXFP4 = SourceQuantization(_packed_names, _partners, _decode_packed, _encode_packed)
"""compressed-tensors' `mxfp4-pack-quantized`, `<module>.weight` under its pair."""


# --------------------------------------------------------------------------
# DeepSeek: quant_method fp8, <m>.weight and <m>.weight_scale_inv
# --------------------------------------------------------------------------

BLOCK = 128
"""DeepSeek's weight_block_size, [128, 128]."""

SCALE_SUFFIX = '_scale_inv'
"""`layer.weight` scales by `layer.weight_scale_inv`."""

E4M3 = ml_dtypes.float8_e4m3fn
"""safetensors' F8_E4M3."""

E4M3_NAMES = (None, 'e4m3', 'float8_e4m3fn')
"""The `fmt` spellings of E4M3 weights. transformers' `FineGrainedFP8Config`
(utils/quantization_config.py:1692-1742, 5.16.1) declares no `fmt` and
always stores float8_e4m3fn, so Qwen3's FP8 repos that omit it are E4M3;
DeepSeek writes 'e4m3' and MiniMax 'float8_e4m3fn'."""


def fp8_format(quantization: Mapping[str, object]) -> tuple[tuple[int, int], bool]:
    """Return the block's rows and columns and whether the scales are ue8m0, from `quantization`.

    The finegrained format or refused: E4M3 weights (`E4M3_NAMES`) in blocks
    of any positive rows and columns, square as DeepSeek's or a row's
    `[1, cols]`, the scales float32 (`scale_fmt` absent or 'float', V3) or
    ue8m0 (V3.2). A per-tensor scale, or a scale format with no rounding rule
    here, is not this format.

    This codec follows transformers 5.16.1's dequantize=True reader: its
    finegrained FP8 quantizer chooses that path on CPU without a GPU/XPU,
    leaves plain Linear modules and decodes their weights to the requested
    dtype. Its CUDA FP8Linear kernels also quantize activations; that
    quantized-kernel forward is outside this weight-only loader's contract.
    DeepSeek-V3's own inference/model.py at 9b4e9788e4a3a731f7567338ed15d3ec549ce03b
    sets gemm_impl='bf16' (line 16); linear dequantizes weights and runs
    F.linear there (lines 155-157). act_quant runs only in its fp8 branch
    (lines 158-160).
    Compressed-tensors keeps input QDQ even after decompressing weights,
    so its activation schemes cannot take the same weight-only path.
    """
    fmt, block, scale_fmt = (quantization.get(key)
                             for key in ('fmt', 'weight_block_size', 'scale_fmt'))
    if (fmt not in E4M3_NAMES or not isinstance(block, list) or len(block) != 2
            or any(type(side) is not int or side < 1 for side in block)
            or scale_fmt not in (None, 'float', 'ue8m0') or quantization.get('weight_per_tensor')):
        raise ValueError(
            f"quantization_config names fp8 with fmt {fmt!r}, weight_block_size "
            f"{block!r} and scale_fmt {scale_fmt!r}; this loader reads e4m3 weights "
            f"in blocks, not per tensor, with float32 or ue8m0 scales and nothing else")
    return (block[0], block[1]), scale_fmt == 'ue8m0'


def _square(block: tuple[int, int], release: str) -> int:
    """The side of a square `block`, the only kind `release` storage holds: its
    row-scaled tensors take a `(1, side)` block beside the square ones."""
    if block[0] != block[1]:
        raise ValueError(f"{release} FP8 storage scales square blocks; weight_block_size is {list(block)}")
    return block[0]


def dequantize_fp8_blocks(weight: Stored, scale_inv: Stored,
                          block: Block = BLOCK, *, runs: int = 1) -> Stored:
    """Return float32(weight[i, j]) * float32(scale_inv[i // rows, j // cols])
    for `block` = (rows, cols), or `block` x `block`.

    `weight` may be in any float dtype, `scale_inv` in any its source stores
    (`_block_scales`: a float, or an E8M0 exponent's raw or typed byte). With
    `runs` the rows are that many equal runs, each tiled in blocks of its own
    from its first row, the scales a run's after another's: a weight stored
    pre-sharded for as many tensor-parallel ranks (MiMo-V2.6's fused qkv).
    """
    if runs > 1:
        return np.concatenate([dequantize_fp8_blocks(part, scale, block) for part, scale in
                               zip(*_runs(weight, scale_inv, runs), strict=True)])
    if weight.ndim != 2 or scale_inv.ndim != 2:
        raise ValueError(
            f"block-scaled dequantization takes a [rows, cols] weight and its "
            f"[row blocks, col blocks] scales, got shapes {weight.shape} and "
            f"{scale_inv.shape}")
    rows, cols = block_sides(block)
    blocks = (math.ceil(weight.shape[0] / rows), math.ceil(weight.shape[1] / cols))
    if scale_inv.shape != blocks:
        raise ValueError(
            f"a {weight.shape} weight in {rows} x {cols} blocks takes a "
            f"{blocks} scale, got {scale_inv.shape}")
    scales = _block_scales(scale_inv)
    if not (unread.valued(weight) and unread.valued(scales)):
        # Of a load without its weights: the decoded weight's shape and dtype, no block row read.
        return Unread(weight.shape, np.float32)
    # Scaled one block row at a time, so no scale array of the weight's size
    # is ever built.
    out = weight.astype(np.float32)
    for index in range(blocks[0]):
        out[index * rows:(index + 1) * rows] *= np.repeat(scales[index], cols)[:weight.shape[1]]
    return out


def _ceil_exponent(values: ArrayLike) -> np.ndarray:
    """The biased exponent of the smallest power of two at or above each
    positive float32 value, read off its bits: the exponent, plus one if any
    mantissa bit is set. DeepGEMM's `ceil_to_ue8m0` and the release kernels'
    `fast_log2_ceil` both round this way."""
    bits = np.asarray(values, np.float32).view(np.uint32)
    return (bits >> 23) + ((bits & 0x007fffff) != 0)


def _ue8m0(scale_inv: np.ndarray) -> np.ndarray:
    """`ceil_to_ue8m0`: a block's scale rounded up to a power of two on its
    bits, clamped to the normal exponents."""
    return (np.clip(_ceil_exponent(scale_inv), 1, 254).astype(np.uint32) << 23).view(np.float32)


def _runs(weight: Stored, scale: Stored | None, runs: int) -> tuple[list, list]:
    """`weight`'s rows as `runs` equal runs, and `scale`'s as many equal runs of block rows."""
    if weight.ndim != 2 or weight.shape[0] % runs or (scale is not None and scale.shape[0] % runs):
        raise ValueError(f"a {weight.shape} weight and its {None if scale is None else scale.shape} scale "
                         f"do not split into {runs} equal runs of rows")
    return np.split(weight, runs), [None] * runs if scale is None else np.split(scale, runs)


def quantize_fp8_blocks(weight: ArrayLike, block: Block = BLOCK, *,
                        ue8m0: bool = False, runs: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Cast `weight` to float8_e4m3fn blocks and the float32 scales that invert them.

    The inverse of `dequantize_fp8_blocks`: a [rows, cols] weight in any float
    dtype, on any device (widened to a host float32 copy exactly first),
    gives a float8_e4m3fn array of its shape and a [ceil(rows / r),
    ceil(cols / c)] `scale_inv` for `block` = (r, c), or `block` x `block`.
    `ue8m0` rounds the scales up to powers of two, as V3.2's config declares.

    This is DeepGEMM's `per_block_cast_to_fp8` (deep_gemm/utils/math.py at
    057ca596), the cast that produces weights in this format, ported
    operation for operation so the bytes agree with it exactly:

        amax = max(|x|) over the block, in float32, clamped up to 1e-4
        scale_inv = amax / 448
        scale_inv = smallest power of two >= scale_inv   # ue8m0 only, on the bits
        q = float8_e4m3fn(x * (1 / scale_inv))

    Not `act_quant` in DeepSeek's inference code, the activation rule: it
    reduces over 1 x 128 tiles and divides where the weight cast multiplies
    by a reciprocal. The partial blocks the reference zero-pads are padded
    with zeros here too, which the 1e-4 floor makes the same reduction.

    The cast needs no clamp. A float32 scale is amax / 448 to within a few
    roundings and a ue8m0 scale is never under it, so a scaled element stays
    within a rounding of 448. E4M3FN rounds everything up to 464 to its 448,
    and that margin is where the libraries part: ml_dtypes sends a value
    above it to NaN where torch saturates. A weight that is not finite is
    refused by name rather than written as a block of NaN. The 1e-4 floor
    keeps every scale a float32 normal. `runs` tiles each of that many equal
    runs of rows on its own, as `dequantize_fp8_blocks` reads them.

    The cast is `dew.nn.fake_quant`'s (`fp8_blocks_on_host`, which a frozen FP8 site packs a host kernel
    with), and `fake_quant.fp8_block_cast` runs it in a traced program, to the same bytes.
    """
    if runs > 1:
        parts = [quantize_fp8_blocks(part, block, ue8m0=ue8m0)
                 for part in _runs(np.asarray(weight), None, runs)[0]]
        return np.concatenate([codes for codes, _ in parts]), np.concatenate([scale for _, scale in parts])
    return fp8_blocks_on_host(weight, block, rounded=_ue8m0 if ue8m0 else np.asarray)


def scaled_names(tensors: Mapping[str, Stored]) -> tuple[str, ...]:
    """The names in `tensors` that have a `<name>_scale_inv` partner, in
    order. A scale whose weight is absent is refused."""
    names = tuple(name.removesuffix(SCALE_SUFFIX) for name in tensors if name.endswith(SCALE_SUFFIX))
    for name in names:
        if name not in tensors:
            raise ValueError(f"{name}{SCALE_SUFFIX} scales {name}, which the checkpoint does not hold")
    return names


def fp8_blocks(block: Block = BLOCK, *, ue8m0: bool = False, grid: Mapping[str, Stored] | None = None,
               loaded: Mapping[str, str | None] | None = None) -> SourceQuantization:
    """Fine-grained FP8 under `_scale_inv` partners. MXFP8 sources retain both planes
    so an unedited block exports with its original codes and scale representation."""
    mxfp8 = ue8m0 and block_sides(block) == (1, GROUP)

    def encode(name: str, weight: np.ndarray) -> dict[str, np.ndarray]:
        partner = name + SCALE_SUFFIX
        if mxfp8 and grid is not None:
            original, scales = _gridded(grid, name, (name, partner))
            decoded = dequantize_fp8_blocks(original, scales, block)
            same = _as_loaded(decoded, np.asarray(weight), None if loaded is None else loaded[name])
            if same.all():
                return {name: original, partner: scales}
            # Every edited block gets a new power of two. Neither an unrelated
            # edit nor the fresh scale of a neighbouring block changes a kept byte.
            retained = np.logical_and.reduceat(same, np.arange(0, same.shape[1], GROUP), axis=1)
            keep = np.repeat(retained, GROUP, axis=1)[:, :same.shape[1]]
            codes, powers = quantize_fp8_blocks(np.where(keep, 0, weight), block, ue8m0=True)
            codes = np.where(keep, original, codes)
            if scales.dtype in _E8M0_DTYPES:
                powers = (powers.view(np.uint32) >> 23).astype(np.uint8).view(scales.dtype)
            return {name: codes, partner: np.where(retained, scales, powers.astype(scales.dtype, copy=False))}
        codes, scales = quantize_fp8_blocks(weight, block, ue8m0=ue8m0)
        return {name: codes, partner: scales}

    return SourceQuantization(
        scaled_names, lambda name: (name + SCALE_SUFFIX,),
        lambda tensors, name: dequantize_fp8_blocks(tensors[name], tensors[name + SCALE_SUFFIX], block),
        encode, grid=lambda name: (name, name + SCALE_SUFFIX) if mxfp8 else (),
        as_packed=partial(_fp8_as_packed, mxfp8=mxfp8))


def _fp8_as_packed(tensors: Mapping[str, Stored], name: str, *, mxfp8: bool) -> PackedWeight | str:
    """A routed expert's MXFP8 projection (`mxfp8`: blocks of one row of 32 inputs, each under a power of two)
    as its member of a packed bank (`quantized_loads.with_banks` stacks its layer's); dense in any other
    block, and for a layer's own Linear, whose one matrix a load decodes once where its product would every
    call."""
    if not mxfp8:
        return "its scales are no powers of two over 32 inputs of a row"
    codes, scales = unread.held(tensors[name]), unread.held(tensors[name + SCALE_SUFFIX])
    if codes.dtype != ml_dtypes.float8_e4m3fn or codes.shape[-1] % GROUP:
        return f"its {codes.dtype} rows of {codes.shape[-1]} are no whole blocks of F8_E4M3 values"
    exponents = _e8m0_bytes(scales, codes)
    if exponents is None:
        return "it holds a scale that is no E8M0 power of two"
    pending = not unread.valued(exponents) and scales.dtype not in _E8M0_DTYPES
    if isinstance(scales, unread.Ranged):
        exponents = Unread(exponents.shape, exponents.dtype)
    return _mxfp8_weight(name, codes, exponents, lambda start, stop: dequantize_fp8_blocks(
        codes[start:stop], scales[start:stop], (1, GROUP)), unread_scales=pending)


_TABLE_SHARD = re.compile(r"\.shard_(\d+)\.weight$")
"""A row shard of an embedding table (`<m>.shard_<i>.weight`, Qwen 4's n-gram tables)."""

TABLE_SCALE = ".weight_scale"
"""An FP8 embedding table's one per-tensor scale, `<m>.weight_scale` (`FP8Embedding`)."""


def _table(name: str) -> tuple[str, bool] | None:
    """The embedding module a tensor `name` stores a table of, `<m>.weight` or a row shard of it, and
    whether it is the table's first tensor (its scale's partner); None for any other name."""
    if (shard := _TABLE_SHARD.search(name)) is not None:
        return name[:shard.start()], shard.group(1) == "0"
    return (name.removesuffix(".weight"), True) if name.endswith(".weight") else None


def _as_loaded(decoded: ArrayLike, given: np.ndarray, loaded: str | None) -> np.ndarray:
    """Whether each value `given` is its code's float32 decode (`decoded`) as the load kept it, in `loaded`'s
    dtype (float32 where a bank was served packed, None: it reaches the export decoded exactly in float32,
    `quantization.PackedDecode`), bit for bit, a zero's sign and a NaN's payload among the bits: both sides
    in one dtype that holds them exactly, float64 where either is, else float32, which holds bfloat16's,
    float16's and float32's values alike (NumPy joins no two 16-bit floats); no copy where they match."""
    kept_as = np.dtype(np.float32 if loaded is None else loaded)
    common = np.dtype(np.float64 if np.float64 in (kept_as, given.dtype) else np.float32)
    bits = np.dtype(f"uint{8 * common.itemsize}")
    as_loaded = np.asarray(decoded, np.float32).astype(kept_as, copy=False).astype(common, copy=False)
    return as_loaded.view(bits) == given.astype(common, copy=False).view(bits)


def fp8_tables(modules: tuple[str, ...], rest: SourceQuantization, grid: Mapping[str, Stored] | None,
               loaded: Mapping[str, str | None] | None) -> SourceQuantization:
    """`rest`, a checkpoint's FP8 format, beside the embedding tables transformers stores in float8_e4m3fn
    under one per-tensor scale (`FP8Embedding`, integrations/finegrained_fp8.py at fbdb715c41eb: the
    embeddings whose names end with one its config's `modules_to_convert` names; a linear so named stays
    an `FP8Linear`, block-scaled, `rest`'s). Each table's tensor, `<m>.weight` or each of its row shards,
    is its codes times the table's `<m>.weight_scale`, rounded to the scale's dtype as the module reads a
    row (`rows.to(scale.dtype) * scale`), unscaled where the table stores no scale (the module's own
    `ones(1)`). The scale is the table's first tensor's partner alone, every shard reading it. A write-back
    keeps each code whose value is the one the load decoded (in the dtype it decoded it into, `loaded`),
    whatever the scale rounds (a zero scale's among them), against the scale and codes the load kept
    (`grid`); a value changed under a zero scale, which no code holds, is refused."""
    claimed: set[str] = set()
    """The table tensors this codec's `names` found, which every later call reads as tables."""

    def scale_of(name: str, held: Mapping[str, Stored] | None = None) -> str | None:
        """The table scale's name for a table tensor of `modules`', else None: one whose block partners
        `held` holds is a linear's (`rest`); else one `names` found, or whose codes a write-back's `grid`
        kept (a block-scaled weight keeps none)."""
        table = _table(name)
        if table is None or not table[0].endswith(modules):
            return None
        if held is not None:
            linear = any(part in held for part in rest.partners(name))
        else:
            linear = name not in claimed and (grid is None or name not in grid)
        return None if linear else table[0] + TABLE_SCALE

    def names(tensors: Mapping[str, Stored]) -> tuple[str, ...]:
        tables = {name: key for name in tensors
                  if (key := scale_of(name, tensors)) is not None and _encoded(name, tensors[name])}
        claimed.update(tables)
        return (*tables, *rest.names({name: tensor for name, tensor in tensors.items()
                                      if name not in tables and name not in tables.values()}))

    def partners(name: str) -> tuple[str, ...]:
        key, table = scale_of(name), _table(name)
        if key is None or table is None:
            return rest.partners(name)
        return (key,) if table[1] else ()

    def scaled(codes: Stored, key: str, held: Mapping[str, Stored]) -> Stored:
        """`codes` times the table's scale as `held` stores it, rounded to the scale's dtype, as float32
        (unscaled where it stores none); a load without its weights its shape alone (`unread.held`)."""
        rows = unread.held(codes).astype(np.float32)
        if (stored := held.get(key)) is None:
            return rows
        scale = unread.held(stored)
        # An E4M3 code holds 4 significant bits and a 16-bit scale 8 or 11, so their product is exact in
        # float32 and rounds once to the scale's dtype, as the module's product in that dtype rounds.
        return (rows * scale.astype(np.float32)).astype(scale.dtype).astype(np.float32)

    def decode(tensors: Mapping[str, Stored], name: str) -> Stored:
        key = scale_of(name, tensors)
        return rest.decode(tensors, name) if key is None else scaled(tensors[name], key, tensors)

    def encode(name: str, weight: np.ndarray) -> dict[str, np.ndarray]:
        key = scale_of(name)
        if key is None:
            return rest.encode(name, weight)
        if grid is None or name not in grid or loaded is None or name not in loaded:
            raise ValueError(f"{name}: a table's write-back reads the codes, scale and dtype its load kept")
        kept = {part: grid[part] for part in (name, key) if part in grid}
        given = np.asarray(weight)
        unchanged = _as_loaded(scaled(kept[name], key, kept), given, loaded[name])
        codes = np.asarray(unread.held(kept[name]))
        if not unchanged.all():
            factor = np.asarray(scaled(np.ones(1, np.float32), key, kept), np.float64)
            wide = given.astype(np.float64)
            if factor[0] == 0 and np.any(~unchanged & (wide != 0)):
                raise ValueError(f"{name} has a zero scale and values its training changed, which no code "
                                 "holds")
            # A zero scale's quotient a zero of the value's sign, its code that zero's.
            quotients = np.divide(wide, factor, out=np.where(np.signbit(wide), -0.0, 0.0), where=factor != 0)
            if np.any(~unchanged & (np.abs(quotients) > E4M3_MAX)):
                raise ValueError(f"{name}'s values pass float8_e4m3fn's range at its table's scale, which "
                                 "the load kept and its write-back reuses")
            codes = np.where(unchanged, codes, quotients.astype(E4M3))
        written = {name: codes.astype(E4M3)}
        if partners(name) and key in kept:
            written[key] = np.asarray(unread.held(kept[key]))
        return written

    def kept_decoded(tensors: Mapping[str, Stored], name: str, dtype: str) -> Stored:
        # A table's rows in the dtype the load keeps them in; any other weight as `rest` keeps it (`kept`).
        if scale_of(name, tensors) is None:
            return rest.kept(tensors, name, dtype)
        return checkpoint_array(decode(tensors, name), dtype)

    def kept_parts(name: str) -> tuple[str, ...]:
        # A table's own codes kept with its scale, so its write-back keeps each code left as loaded.
        return (name, *partners(name)) if scale_of(name) is not None else rest.grid(name)

    return replace(rest, names=names, partners=partners, decode=decode, encode=encode, grid=kept_parts,
                   decode_kept=kept_decoded)


# --------------------------------------------------------------------------
# MiMo-V2.6: quant_method fp8 under store_dtype mxfp4
# --------------------------------------------------------------------------

STORE_SCALE_SUFFIX = '_scale'
"""A routed expert's `<m>.weight` E2M1 pairs scale by `<m>.weight_scale`."""

_ROUTED = re.compile(r'\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight$')
"""A routed expert's projection, `model.layers.N.mlp.experts.E.gate_proj.weight`."""

FUSED_QKV = '.self_attn.qkv_proj.weight'
"""MiMo-V2.6 Pro's fused q, k and v projection."""


def _store_partners(name: str) -> tuple[str, ...]:
    return (name + (STORE_SCALE_SUFFIX if _ROUTED.search(name) else SCALE_SUFFIX),)


def _store_names(tensors: Mapping[str, Stored]) -> tuple[str, ...]:
    """The weights a store_dtype 'mxfp4' checkpoint ships quantized: each
    beside its `_scale_inv` (FP8 blocks) or, a routed expert's, its `_scale`
    (MXFP4). A scale whose weight is absent is refused."""
    names = [*scaled_names(tensors)]
    for name in tensors:
        if name.endswith(STORE_SCALE_SUFFIX) and _ROUTED.search(name.removesuffix(STORE_SCALE_SUFFIX)):
            weight = name.removesuffix(STORE_SCALE_SUFFIX)
            if weight not in tensors:
                raise ValueError(f"{name} scales {weight}, which the checkpoint does not hold")
            names.append(weight)
    return tuple(names)


def _qkv_runs(name: str, runs: int | None) -> int:
    """The runs `name` is stored in: the key heads for the fused qkv, else one."""
    if not name.endswith(FUSED_QKV):
        return 1
    if runs is None:
        raise ValueError(f"{name} is stored in a run a key head, and the config states no "
                         f"num_key_value_heads")
    return runs


def _decode_store(tensors: Mapping[str, Stored], name: str, *, block: int,
                  runs: int | None) -> Stored:
    """A routed expert as MXFP4, `[out, in / 2]` uint8 E2M1 pairs (element 2i
    in the low nibble) under `[out, in / 32]` uint8 E8M0 exponents, as vLLM's
    `Mxfp4MoEMethod` reads them; anything else as FP8 blocks, the fused qkv
    in `runs` runs."""
    partner = _store_partners(name)[0]
    value, scale = tensors[name], tensors[partner]
    if _ROUTED.search(name):
        if value.dtype != np.uint8 or scale.dtype != np.uint8 or value.ndim != 2 or (
                scale.shape != (value.shape[0], 2 * value.shape[1] // GROUP)):
            raise ValueError(f"{name} is a routed expert, which store_dtype 'mxfp4' ships as uint8 "
                             f"[out, in / 2] E2M1 pairs beside a uint8 [out, in / {GROUP}] {partner}, "
                             f"got {value.dtype} {value.shape} and {scale.dtype} {scale.shape}")
        return decode_e2m1(value, scale)
    return dequantize_fp8_blocks(value, scale, block, runs=_qkv_runs(name, runs))


def _encode_store(name: str, weight: np.ndarray, *, block: int,
                  runs: int | None) -> dict[str, np.ndarray]:
    """`name` written back as `_decode_store` reads it. An expert takes the
    MXFP4 rule `quantize_mxfp4` ports, the one whose bytes the release's
    experts are (MiMo-V2.6-Pro-MOPD layer 1 expert 0's gate_proj re-encodes
    to its own codes and exponents); the rest `quantize_fp8_blocks`."""
    partner = _store_partners(name)[0]
    if _ROUTED.search(name):
        codes, exponents = quantize_mxfp4(weight.T[None])
        return {name: codes.reshape(codes.shape[1], -1), partner: exponents[0]}
    return dict(zip((name, partner), quantize_fp8_blocks(weight, block, runs=_qkv_runs(name, runs)),
                    strict=True))


def mxfp4_store(block: int, runs: int | None) -> SourceQuantization:
    """vLLM's `Fp8Config` under store_dtype 'mxfp4' (fp8.py at 78b32b3, the
    MiMo-V2.5 and V2.6 Pro releases): FP8 blocks for every Linear its
    `ignored_layers` leave quantized, the fused qkv pre-sharded in `runs`
    runs over the key heads (mimo_v2.py, `_shard_fp8_qkv_proj`), and MXFP4
    for the routed experts (`Mxfp4MoEMethod`)."""
    return SourceQuantization(_store_names, _store_partners,
                              partial(_decode_store, block=block, runs=runs),
                              partial(_encode_store, block=block, runs=runs))


# --------------------------------------------------------------------------
# DeepSeek-V4: quant_method fp8 beside expert_dtype, <m>.weight and <m>.scale
# --------------------------------------------------------------------------

V4_SCALE_SUFFIX = '.scale'
"""DeepSeek-V4 scales `<m>.weight` by `<m>.scale`."""

V4_SCALE_DTYPES = ('float8_e8m0fnu', 'float32')
"""The dtypes a DeepSeek-V4 FP8 weight's `.scale` ships in: E8M0 exponents
in V4-Flash, V4-Pro and V4.1-Flash, float32 powers of two in V4-Flash-Base
and V4-Pro-Base. The config says neither, so the loader records which."""

_V4_EXPERT = re.compile(r'\.experts\.\d+\.w[123]\.weight$')
"""A routed expert's projection, `layers.N.ffn.experts.E.w1` or under `mtp.N`."""


def deepseek_v4_layout(name: str, fp4_experts: bool) -> Literal['blocks', 'rows', 'fp4']:
    """How the `.scale` beside `name` covers it, as inference/model.py builds
    the module: one per 32 inputs of an FP4 `Linear` for a routed expert
    under expert_dtype 'fp4', one per `block` values of a row of
    `ParallelEngramEmbedding`'s table, one per block of an FP8 `Linear`
    otherwise."""
    if fp4_experts and _V4_EXPERT.search(name):
        return 'fp4'
    return 'rows' if name.endswith('.engram.embed.weight') else 'blocks'


def _v4_names(tensors: Mapping[str, Stored]) -> tuple[str, ...]:
    """The `<m>.weight` names a DeepSeek-V4 checkpoint ships beside a `<m>.scale`, in order.

    A `.scale` whose weight is absent is refused: the checkpoint has lost it.
    """
    names = []
    for name in tensors:
        if name.endswith(V4_SCALE_SUFFIX):
            weight = name.removesuffix(V4_SCALE_SUFFIX) + '.weight'
            if weight not in tensors:
                raise ValueError(f"{name} scales {weight}, which the checkpoint does not hold")
            names.append(weight)
    return tuple(names)


def _v4_partners(name: str) -> tuple[str, ...]:
    return (name.removesuffix('.weight') + V4_SCALE_SUFFIX,)


def _v4_scale_dtype(tensors: Mapping[str, Stored]) -> str | None:
    """The dtype a DeepSeek-V4 checkpoint stores its `.scale` tensors in, or
    None without any. Scales in more than one dtype are refused."""
    stored = sorted({tensors[_v4_partners(name)[0]].dtype.name for name in _v4_names(tensors)})
    if len(stored) > 1:
        raise ValueError(f"a DeepSeek-V4 checkpoint stores its `.scale` tensors in one dtype, "
                         f"this one in {stored}")
    return stored[0] if stored else None


def _decode_v4(tensors: Mapping[str, Stored], name: str, *, block: int,
               fp4_experts: bool) -> Stored:
    """A scaled weight decoded in FP32.

    The release's own dequantization: an FP8 Linear is float32(weight) *
    float32(scale) per block (convert.py on `wo_a`), an engram row is
    float32(weight) * float32(scale) per `block` values (model.py,
    `ParallelEngramEmbedding.forward`), and an FP4 expert is
    FP4_TABLE[code] * float32(scale) per 32 inputs with element 2i in the
    low nibble (convert.py, `cast_e2m1fn_to_e4m3fn`). The one difference is
    code 8, which FP4_TABLE reads as 0.0 and this reads as -0.0, so that a
    decoded weight encodes back to the same byte.
    """
    value = tensors[name]
    partner, layout = _v4_partners(name)[0], deepseek_v4_layout(name, fp4_experts)
    scale = tensors[partner]
    if layout == 'fp4':
        if (
            value.dtype not in _CODE_DTYPES
            or value.ndim != 2
            or scale.dtype != ml_dtypes.float8_e8m0fnu
            or scale.shape != (value.shape[0], 2 * value.shape[1] // GROUP)
            or 2 * value.shape[1] % GROUP
        ):
            raise ValueError(
                f"{name} is a routed expert, which expert_dtype 'fp4' ships as int8 [out, in / 2] E2M1 "
                f"pairs beside a float8_e8m0fnu [out, in / {GROUP}] {partner}, got {value.dtype} "
                f"{value.shape} and {scale.dtype} {scale.shape}")
        return decode_e2m1(value, scale)
    if value.dtype != E4M3 or value.ndim != 2 or scale.dtype.name not in V4_SCALE_DTYPES:
        raise ValueError(
            f"{name} and {partner} are an FP8 weight, float8_e4m3fn beside a scale in one of "
            f"{list(V4_SCALE_DTYPES)}, got {value.dtype} {value.shape} and {scale.dtype}; DeepSeek-V4 "
            f"ships E2M1 pairs for routed experts alone, under expert_dtype 'fp4'")
    if layout == 'blocks':
        return dequantize_fp8_blocks(value, scale, block)
    if value.shape[1] % block or scale.shape != (value.shape[0], value.shape[1] // block):
        raise ValueError(f"{name} is an engram table, [rows, dim] beside a [rows, dim / {block}] "
                         f"{partner}, got {value.shape} and {scale.shape}")
    return dequantize_fp8_blocks(value, scale, (1, block))


def quantize_deepseek_v4_fp4(weight: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """[..., output, input] weights to DeepSeek-V4's int8 E2M1 pairs
    [..., output, input / 2] and float8_e8m0fnu scales [..., output, input / 32].

    The release's FP4 rule, `fp4_quant_kernel` in inference/kernel.py under
    E8M0 scales, per group of 32 inputs: the weight rounds to the bf16 the
    kernel reads; amax is floored at 6 * 2 ** -126; the scale is 2 **
    ceil(log2(amax * float32(1 / 6))) on the float32 bits of that product
    (`fast_round_scale`: the exponent, plus one if any mantissa bit is
    set); each value over the scale saturates at 6 and rounds to the
    nearest E2M1 value, ties to even. An all-zero group takes byte 1.
    """
    groups = _float_groups(weight, "DeepSeek-V4 FP4", ml_dtypes.bfloat16).astype(np.float32)
    amax = np.maximum(np.abs(groups).max(-1), np.float32(E2M1_MAX * 2.0 ** -126))
    exponents = _ceil_exponent(amax * np.float32(1 / E2M1_MAX)).astype(np.uint8)
    codes = encode_e2m1(groups / e8m0_scales(exponents)[..., None], ties='even')
    return (codes.reshape(*groups.shape[:-2], groups.shape[-2] * GROUP // 2).view(np.int8),
            exponents.view(ml_dtypes.float8_e8m0fnu))


def _encode_v4(name: str, weight: np.ndarray, *, block: int, fp4_experts: bool,
               scale_dtype: str | None) -> dict[str, np.ndarray]:
    """`name` written back as a DeepSeek-V4 weight and `.scale`, in the
    layout `deepseek_v4_layout` gives it. An FP8 weight takes
    `quantize_fp8_blocks` under ue8m0, in `block` x `block` blocks or, for an
    engram table, 1 x `block` ones, its scale stored in `scale_dtype`, the
    dtype the source stored its scales in (E8M0 when None). An FP4 expert
    takes `quantize_deepseek_v4_fp4`, whose scales are E8M0."""
    partner, layout = _v4_partners(name)[0], deepseek_v4_layout(name, fp4_experts)
    if layout == 'fp4':
        return dict(zip((name, partner), quantize_deepseek_v4_fp4(weight), strict=True))
    codes, scale_inv = quantize_fp8_blocks(weight, (1, block) if layout == 'rows' else block, ue8m0=True)
    return {name: codes, partner: scale_inv.astype(np.dtype(scale_dtype or V4_SCALE_DTYPES[0]))}


def deepseek_v4(block: int, *, fp4_experts: bool, scale_dtype: str | None = None) -> SourceQuantization:
    """DeepSeek-V4's `.scale` storage at `block`, with routed experts as E2M1
    pairs under `fp4_experts`, written back with scales in `scale_dtype`."""
    return SourceQuantization(
        _v4_names, _v4_partners, partial(_decode_v4, block=block, fp4_experts=fp4_experts),
        partial(_encode_v4, block=block, fp4_experts=fp4_experts, scale_dtype=scale_dtype), _v4_scale_dtype)


# --------------------------------------------------------------------------
# Integer groups: AWQ (quant_method awq) and GPTQ (quant_method gptq)
# --------------------------------------------------------------------------
#
# Both store a Linear's [in, out] weight as `bits`-bit codes packed into int32
# words, with fp16 scales and packed zeros per group of `group_size` inputs:
# w = (code - zero) * scale. The product is taken in fp16, as both libraries'
# torch dequantizers take it (autoawq 0.2.9 awq/utils/packing_utils.py
# `dequantize_gemm`, gptqmodel 7.5 nn_modules/qlinear `dequantize_weight`):
# the float32 product of a small integer and an fp16 scale is exact, so one
# rounding to fp16 is theirs. A trained weight encodes back against the
# source's own scales and zeros, `round((w + zero * scale) / scale)`, both
# libraries' pack rule given scales and zeros (autoawq `WQLinear_GEMM.from_linear`,
# gptqmodel `pack_block`). A weight whose code leaves [0, 2**bits) is refused:
# AutoAWQ 0.2.9 does not clamp it, so it would spill into the neighbouring
# nibbles (gemm.py:196-206), and gptqmodel 7.5 clamps it to the grid's edge
# (`int_block.clamp_(0, maxq)`, qlinear/__init__.py:1284), which saves a
# different weight than the one trained.
#
# Re-encoding against the source grid keeps only changes of half a grid step
# or more: a lightly trained model saves back mostly as its source. A
# min/max grid puts codes on 0 and 2**bits - 1 by construction, so a weight
# at an edge that trains outward past half a step is refused, and a
# substantially trained model is refused as a whole; it saves dense.

AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
"""The column each nibble of an AWQ gemm word holds, nibble 0 in the low bits."""

GPTQ_SUFFIXES = ('.qweight', '.qzeros', '.scales', '.g_idx')
AWQ_SUFFIXES = ('.qweight', '.qzeros', '.scales')


def _words(values: np.ndarray, bits: int) -> np.ndarray:
    """Unsigned codes [..., n] packed low bits first into int32 words [..., n * bits / 32]."""
    per = 32 // bits
    grouped = values.astype(np.uint32).reshape(*values.shape[:-1], -1, per)
    shifts = np.arange(per, dtype=np.uint32) * bits
    return np.bitwise_or.reduce(grouped << shifts, axis=-1).view(np.int32)


def _codes[Held: (np.ndarray, Stored)](words: Held, bits: int) -> Held:
    """int32 words [..., m] to their unsigned codes [..., m * 32 / bits], low bits first."""
    shifts = np.arange(32 // bits, dtype=np.uint32) * bits
    codes = (words.astype(np.int32).view(np.uint32)[..., None] >> shifts) & ((1 << bits) - 1)
    return codes.reshape(*words.shape[:-1], -1).astype(np.int32)


def _scaled_product(codes: Stored, zeros: Stored | int, scales: Stored) -> Stored:
    """`(codes - zeros) * scales` rounded once to the scales' dtype, returned in float32.

    The libraries take this product in the scales' dtype; for codes of at
    most 8 bits and scales of at most float32 the float32 product is exact
    or rounds as theirs does, so one rounding to that dtype is theirs.
    """
    return (
        ((codes - zeros).astype(np.float32) * scales.astype(np.float32))
        .astype(scales.dtype)
        .astype(np.float32)
    )


def _encoded_codes(
    name: str, weight: np.ndarray, zeros: np.ndarray, scales: np.ndarray, bits: int
) -> np.ndarray:
    """`round((w + zero * scale) / scale)` for [in, out] `weight` against per-input
    zeros and scales, refusing codes the packing cannot hold."""
    w, s = weight.astype(np.float64), scales.astype(np.float64)
    codes = np.round((w + zeros * s) / s)
    outside = int(np.count_nonzero((codes < 0) | (codes >= 1 << bits)))
    if outside:
        raise ValueError(
            f"{name}: {outside} trained values fall outside the source's {bits}-bit grid, which the "
            "libraries' packing would spill or clamp; save dense instead, with "
            "dataclasses.replace(pretrained, "
            "config={k: v for k, v in pretrained.config.items() if k != 'quantization_config'}, "
            "quantized={}).save(directory)"
        )
    return codes.astype(np.int32)


def _gridded(
    grid: Mapping[str, Stored] | None, name: str, parts: tuple[str, ...]
) -> tuple[np.ndarray, ...]:
    if grid is None or any(part not in grid for part in parts):
        raise ValueError(f"{name} encodes against the scales and zeros it was loaded with, which this "
                         "codec was not given; save it through the Pretrained that loaded it")
    # An encode reads the grid's values (a load without its weights holds none: `PayloadUnread`).
    return tuple(np.asarray(grid[part]) for part in parts)


def _awq_columns[Held: (np.ndarray, Stored)](words: Held, bits: int) -> Held:
    """AWQ gemm words [..., m] to their codes [..., m * 32 / bits] in column order (`AWQ_ORDER`), the
    inverse of `_awq_words`."""
    codes = _codes(words, bits)
    return codes.reshape(*codes.shape[:-1], -1, 32 // bits)[..., np.argsort(AWQ_ORDER)].reshape(codes.shape)


def _awq_words(codes: np.ndarray, bits: int) -> np.ndarray:
    """Codes [..., n] in column order packed into AWQ gemm words, each word's codes in `AWQ_ORDER`."""
    ordered = codes.reshape(*codes.shape[:-1], -1, 32 // bits)[..., list(AWQ_ORDER)]
    return _words(ordered.reshape(codes.shape), bits)


def _awq_grid[Held: (np.ndarray, Stored)](zeros: Held, scales: Held, inputs: int, *, bits: int,
                                          group: int) -> tuple[Held, Held]:
    """The zero codes and scales of each of `inputs` rows from the stored packed zeros and scales, a row
    taking its `group`'s."""
    rows = np.arange(inputs) // group
    return _awq_columns(zeros, bits)[rows], scales[rows]


def _awq_decode(tensors: Mapping[str, Stored], name: str, *, bits: int, group: int) -> Stored:
    stem = name.removesuffix('.weight')
    codes = _awq_columns(tensors[stem + '.qweight'], bits)
    zeros, scales = _awq_grid(tensors[stem + '.qzeros'], unread.held(tensors[stem + '.scales']),
                              codes.shape[0], bits=bits, group=group)
    return _scaled_product(codes, zeros, scales).T


def _awq_encode(name: str, weight: np.ndarray, *, bits: int, group: int,
                grid: Mapping[str, Stored] | None) -> dict[str, np.ndarray]:
    stem = name.removesuffix('.weight')
    packed_zeros, scales = _gridded(grid, name, (stem + '.qzeros', stem + '.scales'))
    zeros, row_scales = _awq_grid(packed_zeros, scales, weight.shape[1], bits=bits, group=group)
    codes = _encoded_codes(name, weight.T, zeros, row_scales, bits)
    return {stem + '.qweight': _awq_words(codes, bits), stem + '.qzeros': packed_zeros,
            stem + '.scales': scales}


def _packed_format(suffixes: tuple[str, ...], decode, encode, grid: Mapping[str, Stored] | None,
                   **settings) -> SourceQuantization:
    """A packed integer format storing each `<m>.weight` as `<m>` with each of `suffixes`: the packed
    codes first, then the grid (zeros, scales, ...) an encode reuses. `decode` and `encode` take the
    format's `settings` (its bits, its group or its zero convention), the encode `grid` too."""
    stored = partial(_partners, suffixes=suffixes)
    return SourceQuantization(lambda tensors: _paired(tensors, suffixes, '.weight'), stored,
                              partial(decode, **settings), partial(encode, **settings, grid=grid),
                              grid=lambda name: stored(name)[1:])


def awq(bits: int, group: int, grid: Mapping[str, Stored] | None = None) -> SourceQuantization:
    """AutoAWQ's gemm packing: `<m>.qweight` int32 [in, out * bits / 32] in
    `AWQ_ORDER`, `<m>.qzeros` likewise per group, `<m>.scales` fp16 [in / group, out]."""
    return _packed_format(AWQ_SUFFIXES, _awq_decode, _awq_encode, grid, bits=bits, group=group)


_V1_ZERO_OFFSET = {2: 0x55555555, 4: 0x11111111, 8: 0x01010101}
"""What gptqmodel adds to each packed zero word of a v1 ('gptq') checkpoint:
one per code, as an integer add over the word (utils/model.py
`convert_gptq_v1_to_v2_format_module`), carries included."""


def _gptq_zeros[Held: (np.ndarray, Stored)](packed: Held, bits: int, v1: bool) -> Held:
    words = packed.astype(np.int64)
    if v1:
        words = (words + _V1_ZERO_OFFSET[bits]) & 0xFFFFFFFF
    return _codes(words.astype(np.uint32).view(np.int32), bits)


def _gptq_decode(tensors: Mapping[str, Stored], name: str, *, bits: int, v1: bool) -> Stored:
    stem = name.removesuffix('.weight')
    codes = _codes(unread.held(tensors[stem + '.qweight']).T, bits).T
    zeros = _gptq_zeros(unread.held(tensors[stem + '.qzeros']), bits, v1)
    groups = unread.held(tensors[stem + '.g_idx']).astype(np.int64)
    return _scaled_product(codes, zeros[groups], unread.held(tensors[stem + '.scales'])[groups]).T


def _gptq_encode(name: str, weight: np.ndarray, *, bits: int, v1: bool,
                 grid: Mapping[str, Stored] | None) -> dict[str, np.ndarray]:
    stem = name.removesuffix('.weight')
    packed_zeros, scales, groups = _gridded(grid, name, (stem + '.qzeros', stem + '.scales', stem + '.g_idx'))
    rows = groups.astype(np.int64)
    zeros = _gptq_zeros(packed_zeros, bits, v1)
    codes = _encoded_codes(name, weight.T, zeros[rows], scales[rows], bits)
    return {stem + '.qweight': _words(codes.T, bits).T, stem + '.qzeros': packed_zeros,
            stem + '.scales': scales, stem + '.g_idx': groups}


def gptq(bits: int, *, v1: bool, grid: Mapping[str, Stored] | None = None) -> SourceQuantization:
    """GPTQ's packing: `<m>.qweight` int32 [in * bits / 32, out] along inputs,
    `<m>.qzeros` int32 [groups, out * bits / 32] (stored one below the zero in
    a v1 checkpoint), `<m>.scales` fp16 [groups, out] and `<m>.g_idx` [in],
    the group of each input, which act-order permutes."""
    return _packed_format(GPTQ_SUFFIXES, _gptq_decode, _gptq_encode, grid, bits=bits, v1=v1)


def _integer_bits(quantization: Mapping[str, object], method: str) -> int:
    """The `bits` an AWQ or GPTQ config declares, refusing what this loader
    does not decode."""
    bits = _records.integer(quantization.get('bits'), f'{method} bits')
    if method == 'awq':
        if quantization.get('version', 'gemm') != 'gemm' or quantization.get('zero_point', True) is not True:
            raise ValueError(f"awq version {quantization.get('version')!r} with zero_point "
                             f"{quantization.get('zero_point')!r}: this loader reads gemm weights with zero "
                             "points and nothing else")
        if bits != 4:
            raise ValueError(f"awq bits {bits!r}: gemm packs 4-bit weights")
    else:
        if bits not in (2, 4, 8):
            raise ValueError(f"gptq bits {bits!r}: this loader reads 2-, 4- and 8-bit packing")
        if quantization.get('checkpoint_format', 'gptq') not in ('gptq', 'gptq_v2'):
            raise ValueError(f"gptq checkpoint_format {quantization.get('checkpoint_format')!r}: this loader "
                             "reads the gptq and gptq_v2 formats")
    return bits


# --------------------------------------------------------------------------
# compressed-tensors: pack-quantized, float-quantized, int- and naive-quantized
# --------------------------------------------------------------------------
#
# One weights scheme (`QuantizationArgs`) for every config group. A weight
# is (code - zero) * scale, taken in the scale's dtype, as compressed-tensors
# 0.17.1 `dequantize` takes it (quantization/lifecycle/forward_helpers.py
# `_dequantize`), with one scale (and zero) per tensor, output channel, group
# of inputs (in `weight_g_idx` order when act-order stored it) or block.
# `pack-quantized` stores int codes of 1 to 8 bits offset by 2 ** (bits - 1)
# and packed low bits first into int32 words along the input axis
# (compressors/pack_quantized/helpers.py `pack_to_int32`), the zero points
# packed the same way along the output axis, and the unpacked shape as
# `weight_shape`; the other formats store the codes as the weight itself,
# float8_e4m3fn or int8. A save quantizes against the scales and zeros the
# source shipped, as the library's compressor does given them: the weight
# over its scale, plus the zero, clamped to the code range, then rounded
# (ints half to even) or cast (fp8). A value outside the range is clamped,
# as the library clamps it.

COMPRESSED_TENSORS_FORMATS = ('pack-quantized', 'float-quantized', 'int-quantized', 'naive-quantized',
                              'nvfp4-pack-quantized')
"""The compressed-tensors formats `compressed_tensors` reads, beside MXFP4."""


@dataclass(frozen=True)
class _WeightScheme:
    """The fields of compressed-tensors' weight `QuantizationArgs` that say what a code means."""

    format: str
    bits: int
    kind: Literal['int', 'float']
    symmetric: bool
    strategy: Literal['tensor', 'channel', 'group', 'block', 'tensor_group']
    group: int | None
    block: tuple[int, int] | None
    input_scale_dtype: Literal['unrounded', 'float8_e4m3fn'] | None


def _nvfp4_input(activations: Mapping[str, object], form: str,
                 name: str) -> Literal['unrounded', 'float8_e4m3fn']:
    """The local NVFP4 input scheme computed by the checkpoint Qwix provider.

    CT 0.17.1 rounds local scales to E4M3 only when scale_dtype says so;
    RedHatAI/Qwen3-32B-NVFP4 omits it and keeps those scales unrounded.
    """
    expected = {'num_bits': 4, 'type': 'float', 'strategy': 'tensor_group', 'group_size': 16,
                'symmetric': True, 'dynamic': 'local', 'actorder': None, 'block_structure': None}
    required = {'num_bits', 'type', 'strategy', 'group_size', 'dynamic'}
    wrong = [key for key, value in expected.items()
             if activations.get(key, None if key in required else value) != value]
    scale = activations.get('scale_dtype')
    if form != 'nvfp4-pack-quantized' or wrong or scale not in (None, 'torch.float8_e4m3fn'):
        raise ValueError(
            f"config_groups.{name}.input_activations have dynamic={activations.get('dynamic')!r}; "
            "this loader computes local symmetric NVFP4 inputs in groups of 16, with unrounded or "
            "E4M3 scales, and refuses other input quantizers")
    return 'unrounded' if scale is None else 'float8_e4m3fn'


def _weight_scheme(quantization: Mapping[str, object]) -> _WeightScheme:
    """The one weights scheme a compressed-tensors config declares, refusing
    what this loader cannot compute. Local NVFP4 inputs run through the
    checkpoint Qwix provider; other input quantizers remain refused since
    compressed-tensors keeps their QDQ after decompressing weights."""
    form = quantization.get('format')
    if form not in COMPRESSED_TENSORS_FORMATS:
        raise ValueError(f"compressed-tensors format {form!r}: this loader reads "
                         f"{', '.join(COMPRESSED_TENSORS_FORMATS)} and mxfp4-pack-quantized")
    schemes = set()
    for name, group in _config_groups(quantization).items():
        group = _records.record(group, f'config_groups.{name}')
        if group.get('output_activations') is not None:
            raise ValueError(
                f"config_groups.{name}.output_activations quantizes outputs, which this loader does not"
            )
        activations = group.get('input_activations')
        input_dtype = (None if activations is None
                       else _nvfp4_input(_records.record(activations, "input_activations"),
                                         str(form), str(name)))
        weights = _records.record(group.get('weights'), f'config_groups.{name}.weights')
        strategy, kind = weights.get('strategy'), weights.get('type')
        if strategy not in ("tensor", "channel", "group", "block", "tensor_group") or kind not in (
            "int",
            "float",
        ):
            raise ValueError(
                f"config_groups.{name}.weights: {kind!r} codes by {strategy!r}; this loader reads "
                "int or float codes by tensor, channel, group, block or tensor_group"
            )
        if weights.get('dynamic', False):
            raise ValueError(f"config_groups.{name}.weights are dynamic, with no stored scales to read")
        schemes.add(
            _WeightScheme(
                str(form),
                _records.integer(weights.get("num_bits"), "num_bits"),
                kind,
                bool(weights.get("symmetric", True)),
                strategy,
                None
                if weights.get("group_size") is None
                else _records.integer(weights["group_size"], "group_size"),
                _block_structure(weights),
                input_dtype,
            )
        )
    if len(schemes) != 1:
        raise ValueError(
            f"compressed-tensors config_groups declare {len(schemes)} weight schemes; this loader "
            "reads one scheme for every quantized Linear"
        )
    scheme = schemes.pop()
    fits = {
        "pack-quantized": scheme.kind == "int" and 1 <= scheme.bits <= 8,
        "float-quantized": scheme.kind == "float" and scheme.bits == 8,
        "int-quantized": scheme.kind == "int" and scheme.bits == 8,
        "naive-quantized": scheme.bits == 8,
        "nvfp4-pack-quantized": (scheme.kind, scheme.bits, scheme.strategy, scheme.group, scheme.symmetric)
        == ("float", 4, "tensor_group", 16, True),
    }[scheme.format]
    if not fits or (scheme.strategy in ('group', 'tensor_group')) != (scheme.group is not None) \
            or (scheme.strategy == 'block') != (scheme.block is not None):
        raise ValueError(
            f"compressed-tensors {scheme.format} with {scheme.bits}-bit {scheme.kind} codes by "
            f"{scheme.strategy} (group {scheme.group}, block {scheme.block}) is not a layout the "
            "format writes"
        )
    return scheme


def _block_structure(weights: Mapping[str, object]) -> tuple[int, int] | None:
    block = weights.get('block_structure')
    if block is None:
        return None
    if not isinstance(block, list | tuple) or len(block) != 2:
        raise ValueError(f"block_structure {block!r}: a [rows, columns] pair")
    return _records.integer(block[0], 'block_structure'), _records.integer(block[1], 'block_structure')


def _per_input[Held: (np.ndarray, Stored)](values: Held, scheme: _WeightScheme, shape: tuple[int, int],
                                           order: Held | None) -> Held:
    """A per-tensor, per-channel, per-group or per-block table spread over an [output, input] weight."""
    outputs, inputs = shape
    if scheme.strategy == 'tensor':
        return values.reshape(())
    if scheme.strategy == 'channel':
        return values.reshape(outputs, 1)
    if scheme.strategy in ('group', 'tensor_group'):
        assert scheme.group is not None
        return values[:, np.arange(inputs) // scheme.group if order is None else order.astype(np.int64)]
    assert scheme.block is not None
    return values[np.arange(outputs) // scheme.block[0]][:, np.arange(inputs) // scheme.block[1]]


CT_PARTS = {'scale': '.weight_scale', 'packed': '.weight_packed', 'shape': '.weight_shape',
            'global': '.weight_global_scale', 'input_global': '.input_global_scale',
            'zero': '.weight_zero_point', 'order': '.weight_g_idx'}
"""compressed-tensors' tensors beside a weight it codes, by role, each a suffix of the module's name
(`_ct_parts`, `_ct_partners`; `SIDECARS`)."""


def _ct_parts(scheme: _WeightScheme, name: str) -> dict[str, str]:
    roles = ['scale']
    if scheme.format == 'pack-quantized':
        roles += ['packed', 'shape']
    if scheme.format == 'nvfp4-pack-quantized':
        roles += ['packed', 'global', *(['input_global'] if scheme.input_scale_dtype is not None else [])]
    if not scheme.symmetric:
        roles.append('zero')
    stem = name.removesuffix('.weight')
    return {role: stem + CT_PARTS[role] for role in roles}


def _ct_names(scheme: _WeightScheme, tensors: Mapping[str, Stored]) -> tuple[str, ...]:
    """The `<module>.weight` names a checkpoint ships quantized: each module
    with a `weight_scale`, whose other parts the scheme requires."""
    names = sorted(name.removesuffix('_scale') for name in tensors if name.endswith('.weight_scale'))
    for name in names:
        missing = [part for part in _ct_parts(scheme, name).values() if part not in tensors]
        if 'packed' not in _ct_parts(scheme, name) and name not in tensors:
            missing.append(name)
        if missing:
            raise ValueError(f"{name} arrives quantized and the checkpoint holds no {missing}")
    return tuple(names)


def _ct_partners(scheme: _WeightScheme, name: str) -> tuple[str, ...]:
    """The stored tensors besides `name` itself: act-order's `weight_g_idx`
    goes with them when the checkpoint carries one."""
    return (*_ct_parts(scheme, name).values(), name.removesuffix('.weight') + CT_PARTS['order'])


def _unpacked[Held: (np.ndarray, Stored)](words: Held, bits: int, length: int) -> Held:
    """`unpack_from_int32` along the last axis: signed codes, the padding past `length` dropped."""
    return _codes(words, bits)[..., :length] - (1 << (bits - 1))


def _ct_codes(scheme: _WeightScheme, tensors: Mapping[str, Stored], name: str) -> Stored:
    parts = _ct_parts(scheme, name)
    if scheme.format != 'pack-quantized':
        return unread.held(tensors[name]).astype(np.float32)
    outputs, inputs = (int(size) for size in unread.held(tensors[parts['shape']]).reshape(-1))
    return _unpacked(unread.held(tensors[parts['packed']]), scheme.bits, inputs).reshape(outputs, inputs)


@overload
def _ct_zero(scheme: _WeightScheme, tensors: Mapping[str, np.ndarray], name: str,
             shape: tuple[int, int]) -> np.ndarray | int: ...
@overload
def _ct_zero(scheme: _WeightScheme, tensors: Mapping[str, Stored], name: str,
             shape: tuple[int, int]) -> Stored | int: ...
def _ct_zero(scheme: _WeightScheme, tensors: Mapping[str, Stored], name: str,
             shape: tuple[int, int]) -> Stored | int:
    parts = _ct_parts(scheme, name)
    if 'zero' not in parts:
        return 0
    zero = unread.held(tensors[parts['zero']])
    if scheme.format == 'pack-quantized' and scheme.strategy in ('channel', 'group'):
        # Packed along the output axis (packed_dim=0).
        zero = _unpacked(zero.T, scheme.bits, shape[0]).T
    return zero


@overload
def _nvfp4_scales(scheme: _WeightScheme, scales: np.ndarray, overall: np.ndarray,
                  shape: tuple[int, int]) -> np.ndarray: ...
@overload
def _nvfp4_scales(scheme: _WeightScheme, scales: Stored, overall: Stored,
                  shape: tuple[int, int]) -> Stored: ...
def _nvfp4_scales(scheme: _WeightScheme, scales: Stored, overall: Stored,
                  shape: tuple[int, int]) -> Stored:
    """NVFP4's effective per-input scale: the E4M3 group scale over the float32
    global scale, a float32 division, as `_dequantize` divides them."""
    spread = unread.held(_per_input(scales.astype(np.float32), scheme, shape, None))
    return spread / unread.held(overall, np.float32).reshape(())


def _ct_decode(tensors: Mapping[str, Stored], name: str, *, scheme: _WeightScheme) -> Stored:
    """One quantized Linear's weight, float32 [output, input], as the library dequantizes it.

    NVFP4 decompresses into bfloat16: E2M1 codes times the group scale over
    the global scale, taken in float32 and rounded once to bfloat16
    (compressors/nvfp4/base.py `decompress`)."""
    if scheme.format == 'nvfp4-pack-quantized':
        parts = _ct_parts(scheme, name)
        packed = unread.held(tensors[parts['packed']])
        values = unread.lookup(_E2M1_BYTES, _bytes(packed, _CODE_DTYPES)).reshape(
            packed.shape[0], packed.shape[1] * 2)
        scales = _nvfp4_scales(
            scheme,
            unread.held(tensors[parts["scale"]]),
            unread.held(tensors[parts["global"]]),
            (values.shape[0], values.shape[1]),
        )
        return (values * scales).astype(ml_dtypes.bfloat16).astype(np.float32)
    codes = _ct_codes(scheme, tensors, name)
    shape = (codes.shape[0], codes.shape[1])
    scales = unread.held(tensors[_ct_parts(scheme, name)['scale']])
    stored = tensors.get(name.removesuffix('.weight') + CT_PARTS['order'])
    order = None if stored is None else unread.held(stored)
    zero = _ct_zero(scheme, tensors, name, shape)
    zeros = zero if isinstance(zero, int) else _per_input(zero, scheme, shape, order)
    return _scaled_product(codes, zeros, unread.held(_per_input(scales, scheme, shape, order)))


def _ct_encode(name: str, weight: np.ndarray, *, scheme: _WeightScheme,
               grid: Mapping[str, Stored] | None) -> dict[str, np.ndarray]:
    """`name` quantized against the scales, zeros and order its source shipped,
    as compressed-tensors' compressor quantizes given them: `weight / scale`
    and the zero point taken in torch's promotion of the weight's dtype and
    the scales' (float32 when either is, or for bfloat16 with float16)."""
    parts = _ct_parts(scheme, name)
    kept = {role: part for role, part in parts.items()
            if role in ('scale', 'zero', 'shape', 'global', 'input_global')}
    order_name = name.removesuffix('.weight') + CT_PARTS['order']
    stored = dict(zip(kept, _gridded(grid, name, tuple(kept.values())), strict=True))
    order = None if grid is None or order_name not in grid else np.asarray(grid[order_name])
    scales = stored['scale']
    shape = (weight.shape[0], weight.shape[1])
    out: dict[str, np.ndarray] = {part: stored[role] for role, part in kept.items()}
    if scheme.format == 'nvfp4-pack-quantized':
        # The global scale is float32, so the quotient is a float32 division
        # whatever the weight's dtype. A -0.0 keeps its sign: it is what
        # code 8 (-0) decodes to, so an untrained save writes code 8 back.
        # The library's compressor adds its zero point and would write 0
        # there; released checkpoints carry code 8 (Qwen3-0.6B-NVFP4A16: 3.5%
        # of codes), which only a sign-keeping encoding round-trips.
        quotients = weight.astype(np.float32) / _nvfp4_scales(
            scheme, scales, stored["global"], shape
        )
        out[parts['packed']] = encode_e2m1(np.clip(quotients, -E2M1_MAX, E2M1_MAX), ties='even')
        return out
    held = np.asarray(weight)
    # Two float dtypes that differ promote to float32 in torch.
    dtype = scales.dtype if held.dtype == scales.dtype else np.dtype(np.float32)
    zero = 0 if 'zero' not in stored else _ct_zero(scheme, {parts['zero']: stored['zero']}, name, shape)
    zeros = zero if isinstance(zero, int) else _per_input(zero, scheme, shape, order)
    over = (held.astype(dtype).astype(np.float32)
            / _per_input(scales, scheme, shape, order).astype(np.float32)).astype(dtype)
    if not isinstance(zeros, int):
        over = (over.astype(np.float32) + zeros.astype(np.float32)).astype(dtype)
    low, high = ((-E4M3_MAX, E4M3_MAX) if scheme.kind == 'float'
                 else (-(1 << (scheme.bits - 1)), (1 << (scheme.bits - 1)) - 1))
    clamped = np.clip(over.astype(np.float32), low, high)
    if order is not None:
        out[order_name] = order
    if scheme.kind == 'float':
        out[name] = clamped.astype(ml_dtypes.float8_e4m3fn)
        return out
    codes = np.round(clamped).astype(np.int32)
    if scheme.format != 'pack-quantized':
        out[name] = codes.astype(np.int8)
        return out
    per = 32 // scheme.bits
    padded = np.pad(codes + (1 << (scheme.bits - 1)), ((0, 0), (0, -codes.shape[1] % per)))
    out[parts['packed']] = _words(padded, scheme.bits)
    return out


def compressed_tensors(quantization: Mapping[str, object],
                       grid: Mapping[str, Stored] | None = None) -> SourceQuantization:
    """compressed-tensors' pack-quantized, float-quantized, int-quantized and
    naive-quantized weights under the one scheme `quantization` declares."""
    scheme = _weight_scheme(quantization)
    return SourceQuantization(
        partial(_ct_names, scheme), partial(_ct_partners, scheme),
        partial(_ct_decode, scheme=scheme), partial(_ct_encode, scheme=scheme, grid=grid),
        grid=lambda name: (*(part for role, part in _ct_parts(scheme, name).items() if role != 'packed'),
                           name.removesuffix('.weight') + CT_PARTS['order']),
        input_scale_dtype=scheme.input_scale_dtype)


MODELOPT_PARTS = ('.weight_scale', '.weight_scale_2', '.input_scale')
"""ModelOpt's E4M3 block scales, fp32 global weight multiplier and fp32 input multiplier."""

SIDECARS = tuple(sorted({*PACKED_SUFFIXES, '.weight' + SCALE_SUFFIX, '.weight' + STORE_SCALE_SUFFIX,
                         *MODELOPT_PARTS, *GPTQ_SUFFIXES, *CT_PARTS.values()}, key=len, reverse=True))
"""Every codec's tensors beside a weight it stores, by suffix, longest first: they belong to the
module whose `.weight` they code (`hf_decoders.wrapper_route`)."""

MODELOPT_ALGOS = ('NVFP4', 'W4A16_NVFP4', 'FP8')
"""The per-layer algorithms ModelOpt's published mixed table dispatches."""

_MODELOPT_EMPTY_LAYERS: Mapping[str, str] = MappingProxyType({})
"""The immutable layer table for a uniform ModelOpt checkpoint."""

_MODELOPT_FP8_WEIGHTS = {
    'format': 'float-quantized', 'config_groups': {'fp8': {'weights': {
        'num_bits': 8, 'type': 'float', 'strategy': 'tensor', 'symmetric': True, 'dynamic': False}}}}
"""ModelOpt's tensor-scaled FP8 weights use the existing compressed-tensors FP8 codec."""


def governing_layer(module: str, layers: Collection[str]) -> str | None:
    """The key of ModelOpt's `quantized_layers` table (`layers`) that governs `module`'s weights: the
    nearest dotted ancestor of it naming one, itself included; None where none does."""
    stem = module
    while stem:
        if stem in layers:
            return stem
        stem = stem.rsplit('.', 1)[0] if '.' in stem else ''
    return None


def _modelopt_algo(name: str, method: str, layers: Mapping[str, str]) -> str:
    if method != 'MIXED_PRECISION':
        return method
    key = governing_layer(name.removesuffix('.weight'), layers)
    if key is None:
        raise ValueError(f"{name} has no algorithm in ModelOpt quantized_layers")
    return layers[key]


def _modelopt_input_kind(name: str, method: str,
                         layers: Mapping[str, str]) -> Literal['nvfp4', 'fp8', 'none']:
    algo = _modelopt_algo(name, method, layers)
    if algo == 'FP8':
        return 'fp8'
    return 'none' if algo == 'W4A16_NVFP4' else 'nvfp4'


def _modelopt_layer_parts(name: str, algo: str) -> tuple[str, ...]:
    stem = name.removesuffix('.weight')
    parts = (stem + '.weight_scale',)
    if algo != 'FP8':
        parts += (stem + '.weight_scale_2',)
    if algo != 'W4A16_NVFP4':
        parts += (stem + '.input_scale',)
    return parts


def _modelopt_names(tensors: Mapping[str, Stored], *, method: str = 'NVFP4',
                    layers: Mapping[str, str] = _MODELOPT_EMPTY_LAYERS) -> tuple[str, ...]:
    stems = sorted({name.removesuffix(suffix) for name in tensors
                    for suffix in MODELOPT_PARTS if name.endswith(suffix)})
    for stem in stems:
        name = stem + '.weight'
        algo = _modelopt_algo(name, method, layers)
        parts = (name, *_modelopt_layer_parts(name, algo))
        missing = [part for part in parts if part not in tensors]
        if missing:
            raise ValueError(f"{stem}.weight is ModelOpt NVFP4 and the checkpoint holds no {missing}")
        if any(stem + part in tensors for part in ('.pre_quant_scale', '.input_pre_quant_scale')):
            raise ValueError(f"{stem} has ModelOpt pre_quant_scale, "
                             "which this input provider does not compute")
    return tuple(stem + '.weight' for stem in stems)


def _modelopt_scales[Held: (np.ndarray, Stored)](scale: Held, overall: Held) -> Held:
    """ModelOpt NVFP4's scale of each block of 16 inputs, `scale`'s shape: its E4M3 block scale times the
    float32 global scale, one for the tensor or one per leading expert."""
    leading = () if overall.size == 1 else (scale.shape[0], *(1 for _ in scale.shape[1:]))
    return scale.astype(np.float32) * overall.reshape(leading)


def _modelopt_decode(tensors: Mapping[str, Stored], name: str, *, method: str = 'NVFP4',
                     layers: Mapping[str, str] = _MODELOPT_EMPTY_LAYERS) -> Stored:
    """ModelOpt 0.47.0's NVFP4QTensor.dequantize: block scale times global, then codes, then bf16."""
    packed = unread.held(tensors[name])
    algo = _modelopt_algo(name, method, layers)
    parts = _modelopt_layer_parts(name, algo)
    if algo == 'FP8':
        scale = unread.held(tensors[parts[0]])
        if packed.dtype != np.dtype(E4M3) or packed.ndim != 2 or scale.dtype != np.float32 or scale.size != 1:
            raise ValueError(f"{name} must be ModelOpt per-tensor E4M3 FP8 with a scalar float32 scale")
        # Reuse the existing per-tensor FP8 codec with the author's scale
        # rounding in FP8QTensor.dequantize: scale and product both bf16.
        codec = compressed_tensors(_MODELOPT_FP8_WEIGHTS)
        return codec.decode({name: packed, parts[0]: scale.astype(ml_dtypes.bfloat16)}, name)
    held = (unread.held(tensors[part]) for part in parts[:2])
    scale, overall = _modelopt_nvfp4_checked(name, packed, *held)
    values = unread.lookup(_E2M1_BYTES, packed).reshape(*packed.shape[:-1], -1, 16)
    # The author's Python reader maps code 8 to +0; packed bytes remain in
    # the export grid so an untrained save can still keep that source code.
    values = np.where(np.equal(values, 0), np.float32(0), values)
    product = values * _modelopt_scales(scale, overall)[..., None]
    return product.reshape(*packed.shape[:-1], packed.shape[-1] * 2).astype(ml_dtypes.bfloat16).astype(
        np.float32)


def _modelopt_nvfp4_checked(name: str, packed: Stored, scale: Stored, overall: Stored
                            ) -> tuple[Stored, Stored]:
    """A ModelOpt NVFP4 weight's block scales and global scale, refused by name unless its U8 E2M1 pairs
    `packed` hold one E4M3 scale per 16 inputs beside a float32 global scale (one for the tensor or one per
    leading expert), each finite and nonnegative where the load reads values: what its decode
    (`_modelopt_decode`) and its packing (`_modelopt_as_packed`) read."""
    if (packed.dtype != np.uint8 or packed.ndim not in (2, 3) or packed.shape[-1] % 8
            or scale.dtype != np.dtype(E4M3) or scale.shape != (*packed.shape[:-1], packed.shape[-1] // 8)
            or overall.dtype != np.float32 or overall.size not in (1, packed.shape[0])):
        raise ValueError(f"{name} must be ModelOpt U8 E2M1 pairs with one E4M3 scale per 16 inputs "
                         "and scalar float32 weight_scale_2/input_scale")
    if unread.valued(scale) and unread.valued(overall) and (
            not np.isfinite(scale.astype(np.float32)).all() or not np.isfinite(overall).all()
            or (overall < 0).any()):
        raise ValueError(f"{name} ModelOpt scales must be finite and nonnegative")
    return scale, overall


def _modelopt_as_packed(tensors: Mapping[str, Stored], name: str, *, method: str = 'NVFP4',
                        layers: Mapping[str, str] = _MODELOPT_EMPTY_LAYERS) -> PackedWeight | str:
    """A ModelOpt W4A16_NVFP4 weight packed (`SourceQuantization.as_packed`), exactly the values its codes,
    E4M3 block scales and float32 global scale state (code 8 read as +0, as the author's reader reads it):
    its U8 pairs `[out, in / 2]` and scales `[out, in / 16]`, its global scale the tensor's, decoding to the
    stored `[out, in]` (`_paired_bank`). A W4A4 NVFP4 weight's (`NVFP4`) are stored as a W4A16 weight's; its
    stored input scale stays its layer's input quantization
    (`dew.interop.quantized_loads.input_quantization`), its input quantized and dequantized before the packed
    product reads it. Dense for an FP8 weight, whose codes its product multiplies. An expert's
    (`experts.<k>.` in its name) is its own matrix under its own tensor scale, which a load stacks with its
    stack's other members into one bank, each member's tensor scale its own (`quantized_loads.with_banks`)."""
    algo = _modelopt_algo(name, method, layers)
    if algo not in ('W4A16_NVFP4', 'NVFP4'):
        return f"it is stored as {algo}, whose product multiplies its FP8 codes"
    stored = (unread.held(tensors[part]) for part in (name, *_modelopt_layer_parts(name, 'W4A16_NVFP4')))
    packed = next(stored)
    scale, overall = _modelopt_nvfp4_checked(name, packed, *stored)
    if packed.ndim != 2 or overall.size != 1:
        return "it is no matrix of one tensor scale"
    scale_name, overall_name = _modelopt_layer_parts(name, algo)[:2]

    def rows(start: int, stop: int) -> Stored:
        # Its output rows decoded as the whole is (`_modelopt_decode`), from its pairs' and scales' own rows.
        return _modelopt_decode({name: packed[start:stop], scale_name: scale[start:stop],
                                 overall_name: overall}, name, method=method, layers=layers)
    return PackedWeight((packed.shape[0], packed.shape[1] * 2),
                        partial(_paired_bank, packed, scale, overall.reshape(()), signed_zeros=False), rows)


def _modelopt_encode(name: str, weight: np.ndarray, *, grid: Mapping[str, Stored] | None,
                     method: str = 'NVFP4', layers: Mapping[str, str] = _MODELOPT_EMPTY_LAYERS
                     ) -> dict[str, np.ndarray]:
    algo = _modelopt_algo(name, method, layers)
    parts = _modelopt_layer_parts(name, algo)
    held = _gridded(grid, name, (*parts, name))
    if algo == 'FP8':
        codec = compressed_tensors(_MODELOPT_FP8_WEIGHTS, grid={parts[0]: held[0]})
        return {**codec.encode(name, weight), parts[1]: held[1]}
    scale, overall, original = held[0], held[1], held[-1]
    effective = np.repeat(_modelopt_scales(scale, overall), 16, axis=-1)
    if np.any((effective == 0) & (weight != 0)):
        raise ValueError(f"{name} has a zero ModelOpt weight scale and trained values outside its grid")
    quotients = np.divide(weight.astype(np.float32), effective, out=np.zeros_like(effective),
                          where=effective != 0)
    packed = encode_e2m1(np.clip(quotients, -E2M1_MAX, E2M1_MAX), ties='even')
    low_zero = ((original & 15) == 8) & (weight[..., 0::2] == 0)
    high_zero = ((original >> 4) == 8) & (weight[..., 1::2] == 0)
    packed = np.where(low_zero, (packed & 0xf0) | 8, packed)
    packed = np.where(high_zero, (packed & 0x0f) | 0x80, packed).astype(np.uint8)
    return {name: packed, **dict(zip(parts, held[:-1], strict=True))}


def modelopt_nvfp4(config: Mapping[str, object], quantization: Mapping[str, object],
                   grid: Mapping[str, Stored] | None) -> SourceQuantization:
    """ModelOpt's per-layer dispatch, held to the author's exporter and quantizers.

    One algorithm for every quantized layer (`quant_algo` FP8, NVFP4 or
    W4A16_NVFP4, as ModelOpt 0.47.0 writes a checkpoint of one scheme) or a
    published table of them (`MIXED_PRECISION`, `quantized_layers`). FP8 and
    NVFP4 own their stored input multipliers; W4A16_NVFP4 stores only
    quantized weights even when generic config_groups advertise an input
    quantizer. A layer is quantized where its scales are stored, so experts
    left dense read as dense; an expert stack's input quantizers are refused
    where the weights bind (`dew.interop.pretrained`). The checkpoint Qwix
    provider reads each accepted Linear's input rule.
    """
    method = quantization.get('quant_algo')
    if method not in (*MODELOPT_ALGOS, 'MIXED_PRECISION'):
        raise ValueError(f"quant_method 'modelopt' quant_algo {method!r} has no input rule in this loader")
    if quantization.get('kv_cache_quant_algo') is not None or quantization.get('kv_cache_scheme') is not None:
        raise ValueError("ModelOpt KV cache quantization is not computed by this loader")
    layers: dict[str, str] = {}
    if method == 'MIXED_PRECISION':
        if not isinstance(quantization.get('quantized_layers'), Mapping):
            raise ValueError("ModelOpt MIXED_PRECISION quantized_layers must declare every algorithm")
        declared = _records.record(quantization['quantized_layers'], 'ModelOpt quantized_layers')
        if not declared:
            raise ValueError("ModelOpt MIXED_PRECISION quantized_layers must declare every algorithm")
        entries = {str(name): _records.record(entry, f'ModelOpt quantized_layers.{name}')
                   for name, entry in declared.items()}
    else:
        entries = {'': quantization}
    for name, entry in entries.items():
        algo = entry.get('quant_algo')
        if algo not in MODELOPT_ALGOS:
            raise ValueError(f"ModelOpt {name} quant_algo {algo!r} has no input rule in this loader")
        if algo in ('NVFP4', 'W4A16_NVFP4') and entry.get('group_size', 16) != 16:
            raise ValueError(f"ModelOpt {name or 'quant_algo'} group_size must be 16")
        if algo == 'NVFP4' and '.experts' in name:
            raise ValueError(f"ModelOpt {name} per-expert input activations are not computed")
        if name:
            layers[name] = str(algo)
    # config_groups can advertise W4A4 for a W4A16_NVFP4 layer. The published
    # algorithm, uniform or per layer, is the deployment dispatch contract.
    return SourceQuantization(
        partial(_modelopt_names, method=str(method), layers=layers),
        lambda name: _modelopt_layer_parts(name, _modelopt_algo(name, str(method), layers)),
        partial(_modelopt_decode, method=str(method), layers=layers),
        partial(_modelopt_encode, grid=grid, method=str(method), layers=layers),
        grid=lambda name: (*_modelopt_layer_parts(name, _modelopt_algo(name, str(method), layers)), name),
        input_scale_dtype='float8_e4m3fn', input_format='modelopt', input_suffix='.input_scale',
        input_kind=partial(_modelopt_input_kind, method=str(method), layers=layers),
        as_packed=partial(_modelopt_as_packed, method=str(method), layers=layers))


# --------------------------------------------------------------------------
# Dispatch from quantization_config
# --------------------------------------------------------------------------

def _refuse_mlx(config: Mapping[str, object]) -> None:
    """Refuse MLX quantization by name.

    mlx-lm writes its affine group quantization as `quantization` (and, in
    older conversions, the same record as `quantization_config`) with
    `group_size` and `bits` and no `quant_method`, over MLX's own tensor
    names (`.scales`, `.biases`).
    """
    for key in ("quantization", "quantization_config"):
        entry = config.get(key)
        if (
            isinstance(entry, Mapping)
            and "quant_method" not in entry
            and {"bits", "group_size"} <= entry.keys()
        ):
            raise ValueError(
                f"{key} {dict(entry)!r} is MLX quantization ({entry['bits']}-bit weights in groups "
                f"of {entry['group_size']}), which Dew does not dequantize; load the unquantized "
                "safetensors repo it was converted from (the model card's base_model)")


QUANTIZATION_CONFIG = "quantization_config"
"""The config field a source's quantization is declared in (`quantization_record`)."""
EXPERT_DTYPE = "expert_dtype"
"""The config field DeepSeek-V4 names its routed experts' storage in, in its quantization_config or beside
it (`source_quantization`)."""
CODEC_FIELDS = frozenset({QUANTIZATION_CONFIG, EXPERT_DTYPE})
"""The root config fields this codec reads (`source_quantization`), rather than any family: it decodes the
weights they name and refuses a format it cannot, before a family translator sees the config."""


# --------------------------------------------------------------------------
# Inkling 2's experts (fused banks under modelopt NVFP4 or fp8 [1, 32] ue8m0, read by their layout)
# --------------------------------------------------------------------------
#
# thinkingmachines/Inkling-2-Mini states `{quant_method: modelopt, quant_algo: NVFP4}` and stores its
# routed experts alone quantized, in no ModelOpt export's names: each layer's `w13_weight` and `w2_weight`
# `[experts, rows, columns]` beside `_scale`, either NVFP4 (U8 packed E2M1 pairs, the even element in the
# low nibble, an F8_E4M3 scale per 16 values and a per-expert factor `_amax` [experts] over
# `_outer_scale_denominator` [1], layers 0-19) or MXFP8 (F8_E4M3 values under a U8 power-of-two exponent
# per 32, layers 20-23; read off the release's shard headers). transformers dequantizes them so
# (core_model_loading.py `Inkling2LoopDequantizeExperts` at 3a96649): every product in float32, the
# group's scale first and the expert's factor after.

_INKLING2_PARTS = ("_scale", "_amax", "_outer_scale_denominator")

_INKLING2_BANKS = (".w13_weight", ".w2_weight")
"""An Inkling 2 expert bank's name ends so (`_inkling2_names`): its fused gate and up, or its down, banks
`[experts, rows, columns]`, a tensor layout no other format stores under these names."""


def _inkling2_bank(name: str) -> bool:
    return name.endswith(_INKLING2_BANKS)


def with_expert_banks(banks: SourceQuantization, rest: SourceQuantization) -> SourceQuantization:
    """`rest`, a checkpoint's format as its quantization_config states it, beside Inkling 2's expert banks
    (`inkling2_experts`) wherever the checkpoint stores them (`_inkling2_bank`): the codec is chosen by the
    tensors' layout, not the release's model_type, so a release of another type that stores its experts
    so (Inkling-2-Small's NVFP4 under modelopt, its MXFP8 under fp8 `[1, 32]` ue8m0 blocks) reads them as
    Inkling 2's do, and every other weight as `rest` reads it."""

    def names(tensors: Mapping[str, Stored]) -> tuple[str, ...]:
        held = _inkling2_names(tensors)
        parted = {name + part for name in held for part in ("", *_INKLING2_PARTS)}
        return (*held, *rest.names({name: tensor for name, tensor in tensors.items() if name not in parted}))

    def chosen(name: str) -> SourceQuantization:
        return banks if _inkling2_bank(name) else rest

    return replace(rest, names=names, partners=lambda name: chosen(name).partners(name),
                   decode=lambda tensors, name: chosen(name).decode(tensors, name),
                   encode=lambda name, weight: chosen(name).encode(name, weight),
                   grid=lambda name: chosen(name).grid(name),
                   decode_kept=lambda tensors, name, dtype: chosen(name).kept(tensors, name, dtype),
                   as_packed=lambda tensors, name: chosen(name).as_packed(tensors, name))


def _inkling2_names(tensors: Mapping[str, Stored]) -> tuple[str, ...]:
    names = tuple(sorted(name.removesuffix("_scale") for name in tensors
                         if name.endswith((".w13_weight_scale", ".w2_weight_scale"))))
    for name in names:
        held = [part for part in ("", "_amax", "_outer_scale_denominator") if name + part in tensors]
        if held not in ([""], ["", "_amax", "_outer_scale_denominator"]):
            raise ValueError(f"{name} holds {held} beside its scale: MXFP8 its values alone, NVFP4 its "
                             "codes, amax and outer_scale_denominator")
    return names


def _decode_inkling2(tensors: Mapping[str, Stored], name: str) -> Stored:
    """One expert bank, float32 `[experts, rows, columns]`, as transformers dequantizes it."""
    bank = _inkling2_as_packed(tensors, name)
    return bank.rows(0, bank.shape[0])


def _kept_inkling2(tensors: Mapping[str, Stored], name: str, param_dtype: str) -> Stored:
    """`_decode_inkling2`'s bank in the dtype `param_dtype` keeps it in, its experts decoded at once
    (`across`) and each cast as it is decoded, so the host holds the float32 values of the experts in hand
    and never the whole bank's."""
    if not all(unread.valued(tensors[part]) for part in (name, *(name + part for part in _INKLING2_PARTS))
               if part in tensors):
        return checkpoint_array(_decode_inkling2(tensors, name), param_dtype)
    bank = _inkling2_as_packed(tensors, name)
    out = np.empty(bank.shape, checkpoint_dtype(np.dtype(np.float32), param_dtype))

    def decode(expert: int) -> None:
        out[expert] = bank.rows(expert, expert + 1)[0]

    across(decode, bank.shape[0])
    return out


def _inkling2_factor(tensors: Mapping[str, Stored], name: str) -> Stored:
    """An NVFP4 bank's factor `amax / outer_scale_denominator`, flat: one an expert, or one the bank's,
    however its release lays the two out (`[experts]`, `[1, experts]` over a scalar, ...)."""
    return (unread.held(tensors[name + "_amax"], np.float32)
            / unread.held(tensors[name + "_outer_scale_denominator"], np.float32)).reshape(-1)


def _inkling2_nvfp4(codes: Stored, scales: Stored, factor: Stored) -> Stored:
    """NVFP4 experts `[experts, rows, columns / 2]` of packed E2M1 pairs under their F8_E4M3 scales per 16
    and their flat factor (`_inkling2_factor`, one an expert or one the bank's), float32, as transformers
    dequantizes them."""
    groups = unread.lookup(_E2M1_BYTES, codes).reshape(*scales.shape, 16)
    values = groups * scales.astype(np.float32)[..., None]
    values = values * factor.reshape(-1, *(1,) * (values.ndim - 1))
    return values.reshape(*codes.shape[:-1], 2 * codes.shape[-1])


def _encode_inkling2(name: str, weight: np.ndarray, *, grid: Mapping[str, Stored] | None,
                     loaded: Mapping[str, str | None]) -> dict[str, np.ndarray]:
    """One expert bank `[experts, rows, columns]` written back as its release stored it, against the scales
    its source shipped (`grid`, as ModelOpt's encoder writes against its own, `_modelopt_encode`). A value
    equal to its stored code's decode as the load kept it (`_decode_inkling2`'s arithmetic, rounded to the
    dtype the load decoded the bank into, `loaded`) keeps that code, whatever dtype the export hands the
    value in (a bfloat16 load's tree, or that tree widened to float32), so a bank its training left as
    loaded writes its codes back bit for bit, whatever its scales round (a zero scale, an expert factor a
    group scale's product underflows, a decode the load's dtype rounds to zero); any other value, as it is
    given, over its group's scale and its expert's factor, taken in float64, rounds to the nearest code,
    saturating at E2M1's +-6 (NVFP4) or E4M3's +-448 (MXFP8). A value no code of a zero scale holds is
    refused, as is a bank the load recorded no dtype of."""
    if name not in loaded:
        raise ValueError(f"{name}: its load recorded no dtype it decoded the bank into, which a value left "
                         "as loaded is told apart in")
    given = np.asarray(weight)
    if grid is not None and name + "_amax" in grid:
        scale, amax, denominator, original = _gridded(
            grid, name, (name + "_scale", name + "_amax", name + "_outer_scale_denominator", name))
        stored = np.asarray(_bytes(original, _CODE_DTYPES))
        decoded = _decode_inkling2({name: original, name + "_scale": scale, name + "_amax": amax,
                                    name + "_outer_scale_denominator": denominator}, name)
        kept = _as_loaded(decoded, given, loaded[name])
        packed = stored
        if not kept.all():
            factor = (np.asarray(amax, np.float32) / np.asarray(denominator, np.float32)).astype(np.float64)
            effective = (np.repeat(np.asarray(scale).astype(np.float64), 16, axis=-1)
                         * factor.reshape(-1, *(1,) * (given.ndim - 1)))
            wide = given.astype(np.float64)
            # Under a zero scale every code decodes to a zero, of the code's sign times the scale's: a
            # changed zero takes the code of its own sign so; any other changed value none holds.
            zeroed = (effective == 0) & ~kept
            if np.any(zeroed & (wide != 0)):
                raise ValueError(f"{name} has a zero NVFP4 scale and trained values outside its grid")
            # A zero scale's quotient a zero of the value's sign over the scale's, which the encoder packs.
            signed = np.where(zeroed & (np.signbit(wide) ^ np.signbit(effective)), -0.0, 0.0)
            quotients = np.divide(wide, effective, out=signed, where=effective != 0)
            fresh = encode_e2m1(quotients, ties='even')
            # Each byte's half the stored code keeps from the stored byte, the other from the fresh one.
            low = np.where(kept[..., 0::2], stored & 0x0f, fresh & 0x0f)
            high = np.where(kept[..., 1::2], stored & 0xf0, fresh & 0xf0)
            packed = (low | high).astype(np.uint8)
        return {name: packed.view(np.asarray(original).dtype), name + "_scale": np.asarray(scale),
                name + "_amax": np.asarray(amax), name + "_outer_scale_denominator": np.asarray(denominator)}
    exponents, original = _gridded(grid, name, (name + "_scale", name))
    decoded = _decode_inkling2({name: original, name + "_scale": exponents}, name)
    kept = _as_loaded(decoded, given, loaded[name])
    codes = np.asarray(original).view(np.uint8)
    if not kept.all():
        # A group whose E8M0 scale is 0xff decodes every code of it to NaN, so no other value is one any code
        # of it holds: an edit to anything but a NaN there is refused, not written back as NaN (audit
        # 2026-11-27 P04); its untouched values are kept bit for bit above.
        # The fresh codes of a bank its training changed alone: each group of 32 over its own power.
        powers = e8m0_scales(np.asarray(exponents)).astype(np.float64)[..., None]
        grouped = given.astype(np.float64).reshape(*powers.shape[:-1], 32)
        unscaled = np.isnan(powers)
        if unscaled.any():
            edited = ~kept.reshape(grouped.shape) & unscaled & ~np.isnan(grouped)
            if edited.any():
                raise ValueError(f"{name} has {int(edited.sum())} values edited in MXFP8 groups whose scale "
                                 "is NaN (E8M0 0xff), which no code of theirs holds")
        fresh = np.clip(grouped / powers, -E4M3_MAX, E4M3_MAX).astype(ml_dtypes.float8_e4m3fn)
        codes = np.where(kept, codes, fresh.view(np.uint8).reshape(codes.shape))
    return {name: codes.view(ml_dtypes.float8_e4m3fn), name + "_scale": np.asarray(exponents)}


def _inkling2_as_packed(tensors: Mapping[str, Stored], name: str) -> PackedWeight:
    """An Inkling 2 expert bank packed (`SourceQuantization.as_packed`) as either format stores it, K-major
    `[experts, out, in]`: MXFP8's F8_E4M3 values and U8 exponents a `formats.MxFp8Bank`'s two planes as they
    are (`_mxfp8_weight`), NVFP4's packed E2M1 pairs, F8_E4M3 block scales and per-expert float32 factor
    `amax / outer_scale_denominator` a `formats.NvFp4`'s (`_paired_bank`)."""
    stored, scales = unread.held(tensors[name]), unread.held(tensors[name + "_scale"])
    if stored.ndim != 3:
        raise ValueError(f"{name} is a bank [experts, rows, columns], got {stored.shape}")
    if name + "_amax" not in tensors:
        exponents = _bytes(scales, _E8M0_DTYPES)
        return _mxfp8_weight(name, stored, exponents, lambda start, stop: mxfp8_on_host(
            stored[start:stop], exponents[start:stop]))
    codes = _bytes(stored, _CODE_DTYPES)
    experts, outputs, pairs = codes.shape
    if (scales.dtype != ml_dtypes.float8_e4m3fn or pairs % 8 != 0
            or scales.shape != (experts, outputs, pairs // 8)):
        raise ValueError(f"{name} is NVFP4, packed E2M1 pairs under an F8_E4M3 scale per 16, got "
                         f"{codes.shape} under {scales.dtype} {scales.shape}")
    factor = _inkling2_factor(tensors, name)
    if factor.size not in (1, experts):
        raise ValueError(f"{name} NVFP4 outer scale expects 1 or {experts} entries, got {factor.size}")
    factor = (np.broadcast_to(factor, (experts,)) if unread.valued(factor)
              else Unread((experts,), np.float32))

    def rows(start: int, stop: int) -> Stored:
        return _inkling2_nvfp4(codes[start:stop], scales[start:stop], factor[start:stop])

    return PackedWeight((experts, outputs, 2 * pairs),
                        partial(_paired_bank, codes, scales, factor, signed_zeros=True), rows)


def inkling2_experts(grid: Mapping[str, Stored] | None = None,
                     loaded: Mapping[str, str | None] | None = None) -> SourceQuantization:
    """Inkling 2's NVFP4 and MXFP8 expert banks (the section above), read as transformers dequantizes them
    and written back against the scales the source shipped (`grid`), each bank's values told apart from
    its load's in the dtype the load decoded it into (`loaded`, `_encode_inkling2`), and served packed as
    either format stores it (`_inkling2_as_packed`)."""
    return SourceQuantization(
        _inkling2_names, lambda name: tuple(name + part for part in _INKLING2_PARTS), _decode_inkling2,
        partial(_encode_inkling2, grid=grid, loaded={} if loaded is None else loaded),
        grid=lambda name: (name, *(name + part for part in _INKLING2_PARTS)),
        decode_kept=_kept_inkling2, as_packed=_inkling2_as_packed)


def quantization_record(config: Mapping[str, object]) -> Mapping[str, object] | None:
    """A config's `quantization_config`, or its text_config's where it declares it there alone (KimiK3Config
    lifts `text_config.quantization_config` onto itself, configuration_kimi_k3.py:282-283); None for
    neither, and ValueError for one that is no object."""
    quantization = config.get(QUANTIZATION_CONFIG)
    text = config.get("text_config")
    if quantization is None and isinstance(text, Mapping):
        quantization = text.get(QUANTIZATION_CONFIG)
    if quantization is not None and not isinstance(quantization, Mapping):
        raise ValueError(f"quantization_config must be an object, got {quantization!r}")
    return quantization


def source_quantization(config: Mapping[str, object], *, scale_dtype: str | None = None,
                        grid: Mapping[str, Stored] | None = None,
                        loaded: Mapping[str, str | None] | None = None) -> SourceQuantization | None:
    """Return the format a config's `quantization_config` declares, or None.

    A wrapper may declare it on its text_config alone (`quantization_record`).
    An fp8 config that declares `expert_dtype`, in quantization_config or
    beside it, is DeepSeek-V4's `.scale` storage; `scale_dtype` is the dtype
    the source stored those scales in, which the codec writes back,
    `grid` the scales and zeros an integer format encodes against
    (`SourceQuantization.grid`), and `loaded` the dtype a load decoded each
    quantized weight into (`Pretrained.quantized_dtypes`), against which a
    format whose writer keeps a value left as loaded tells it apart.
    """
    _refuse_mlx(config)
    quantization = quantization_record(config)
    if quantization is None:
        return None
    method = quantization.get("quant_method")
    if method == "fp8" and (EXPERT_DTYPE in quantization or EXPERT_DTYPE in config):
        # `fp8_format`'s blocks under ue8m0 scales, the only kind an E8M0
        # `.scale` holds. expert_dtype 'fp4' ships routed experts as E2M1
        # pairs (inference/model.py `Linear` under float4_e2m1fn_x2), 'fp8' or
        # null as FP8 blocks like every other Linear (the Base releases).
        block, ue8m0 = fp8_format(quantization)
        side = _square(block, "DeepSeek-V4's")
        experts = quantization.get(EXPERT_DTYPE, config.get(EXPERT_DTYPE))
        if not ue8m0:
            raise ValueError(
                f"quantization_config declares expert_dtype, DeepSeek-V4's `.scale` storage, with scale_fmt "
                f"{quantization.get('scale_fmt')!r}; those scales are powers of two, scale_fmt 'ue8m0'")
        if experts not in ("fp4", "fp8", None):
            raise ValueError(f"expert_dtype {experts!r}: DeepSeek-V4 ships routed experts as fp4 E2M1 "
                             f"pairs or as fp8 blocks and nothing else")
        return deepseek_v4(side, fp4_experts=experts == "fp4", scale_dtype=scale_dtype)
    if method == "fp8" and quantization.get("store_dtype") is not None:
        block, ue8m0 = fp8_format(quantization)
        side = _square(block, "MiMo-V2.6's")
        stored, group = quantization["store_dtype"], quantization.get("mxfp4_block_size", GROUP)
        if stored != "mxfp4" or group != GROUP or ue8m0:
            raise ValueError(f"quantization_config stores fp8 as {stored!r} in groups of {group!r}; this "
                             f"loader reads store_dtype 'mxfp4' in groups of {GROUP} beside float32 FP8 "
                             f"block scales")
        heads = config.get("num_key_value_heads")
        return mxfp4_store(side, None if heads is None else _records.integer(heads, "num_key_value_heads"))
    if method == "fp8":
        block, ue8m0 = fp8_format(quantization)
        if block == (1, 32) and ue8m0:
            # MXFP8: E4M3 values under one power-of-two exponent per 32 inputs, Inkling 2's MXFP8 banks among
            # them (Inkling-2-Small-MXFP8), read by their layout.
            blocks = fp8_blocks(block, ue8m0=True, grid=grid, loaded=loaded)
            return with_expert_banks(inkling2_experts(grid, loaded), blocks)
        tables = _records.strings(quantization.get("modules_to_convert") or [], "modules_to_convert")
        # The embedding tables it stores in FP8 under one scale each (Qwen4-35B-A3B-FP8's n-gram tables).
        blocks = fp8_blocks(block, ue8m0=ue8m0)
        return fp8_tables(tuple(tables), blocks, grid, loaded) if tables else blocks
    if method == "mxfp4":
        return MXFP4
    if method == "compressed-tensors":
        if quantization.get("format") != "mxfp4-pack-quantized":
            return compressed_tensors(quantization, grid)
        packed_mxfp4_format(quantization)
        return PACKED_MXFP4
    if method == "awq":
        # AWQ's decode reads each input's group from group_size; GPTQ's reads
        # it from g_idx, so any group_size holds there.
        group = quantization.get("group_size")
        if not isinstance(group, int) or isinstance(group, bool) or group <= 0:
            raise ValueError(f"awq group_size {group!r}: a positive group of inputs per scale")
        return awq(_integer_bits(quantization, "awq"), group, grid)
    if method == "gptq":
        return gptq(_integer_bits(quantization, "gptq"),
                    v1=quantization.get("checkpoint_format", "gptq") == "gptq", grid=grid)
    if method == "modelopt":
        # Inkling 2's expert banks wherever a checkpoint stores them, by their layout (`with_expert_banks`).
        return with_expert_banks(inkling2_experts(grid, loaded), modelopt_nvfp4(config, quantization, grid))
    raise ValueError(
        f"quantization_config names quant_method {method!r}; this loader reads fp8 (DeepSeek's "
        f"blocks and V4 `.scale` storage), mxfp4 (GPT OSS), compressed-tensors "
        f"({', '.join(COMPRESSED_TENSORS_FORMATS)} and mxfp4-pack-quantized), awq (AutoAWQ's gemm), "
        f"gptq and modelopt (NVFP4, or MIXED_PRECISION layers of {', '.join(MODELOPT_ALGOS)}) "
        f"and nothing else")
