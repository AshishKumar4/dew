"""Integer groups: AWQ (`quant_method` awq) and GPTQ (`quant_method` gptq), read by `integer_groups`.

Both store a Linear's [in, out] weight as `bits`-bit codes packed into int32
words, with fp16 scales and packed zeros per group of `group_size` inputs:
w = (code - zero) * scale. The product is taken in fp16, as both libraries'
torch dequantizers take it (autoawq 0.2.9 awq/utils/packing_utils.py
`dequantize_gemm`, gptqmodel 7.5 nn_modules/qlinear `dequantize_weight`):
the float32 product of a small integer and an fp16 scale is exact, so one
rounding to fp16 is theirs. A trained weight encodes back against the
source's own scales and zeros, `round((w + zero * scale) / scale)`, both
libraries' pack rule given scales and zeros (autoawq `WQLinear_GEMM.from_linear`,
gptqmodel `pack_block`). A weight whose code leaves [0, 2**bits) is refused:
AutoAWQ 0.2.9 does not clamp it, so it would spill into the neighbouring
nibbles (gemm.py:196-206), and gptqmodel 7.5 clamps it to the grid's edge
(`int_block.clamp_(0, maxq)`, qlinear/__init__.py:1284), which saves a
different weight than the one trained.

Re-encoding against the source grid keeps only changes of half a grid step
or more: a lightly trained model saves back mostly as its source. A
min/max grid puts codes on 0 and 2**bits - 1 by construction, so a weight
at an edge that trains outward past half a step is refused, and a
substantially trained model is refused as a whole; it saves dense.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

import numpy as np

from dew import _records
from dew.interop import unread
from dew.interop.codecs import (
    GPTQ_SUFFIXES,
    SourceQuantization,
    _codes,
    _gridded,
    _paired,
    _partners,
    _scaled_product,
    _words,
)
from dew.interop.unread import Stored

AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
"""The column each nibble of an AWQ gemm word holds, nibble 0 in the low bits."""

AWQ_SUFFIXES = ('.qweight', '.qzeros', '.scales')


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


def integer_groups(quantization: Mapping[str, object], grid: Mapping[str, Stored] | None
                   ) -> SourceQuantization:
    """The packing an awq or gptq `quantization_config` declares, encoding against `grid`."""
    if quantization.get("quant_method") == "awq":
        # AWQ's decode reads each input's group from group_size; GPTQ's reads
        # it from g_idx, so any group_size holds there.
        group = quantization.get("group_size")
        if not isinstance(group, int) or isinstance(group, bool) or group <= 0:
            raise ValueError(f"awq group_size {group!r}: a positive group of inputs per scale")
        return awq(_integer_bits(quantization, "awq"), group, grid)
    return gptq(_integer_bits(quantization, "gptq"),
                v1=quantization.get("checkpoint_format", "gptq") == "gptq", grid=grid)
