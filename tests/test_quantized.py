"""DeepSeek's block-scaled FP8, read against `weight_dequant` and written
against DeepGEMM's `per_block_cast_to_fp8`.

tools/deepseek_kernels_reference.py runs V3's Triton `weight_dequant`,
fetched at a pinned commit, on a CUDA GPU over fixed codes and scales, and
`dequantize_fp8_blocks` is held to its float32 bits (tests/fixtures/codecs/
deepseek_kernels.npz). tools/deepgemm_fp8_reference.py runs `per_block_cast_to_fp8` of DeepGEMM's
deep_gemm/utils/math.py, fetched at a pinned commit, on fixed operands, and
`quantize_fp8_blocks` is held to its bytes (tests/fixtures/codecs/
deepgemm_fp8.npz). `decode_e4m3fn` reads a written file by E4M3FN's bit
fields, sharing no code with ml_dtypes, torch or the writer. The network
tests run the encoder over DeepSeek's own shipped bytes.
"""

from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from dew.interop.codecs import dequantize_fp8_blocks, quantize_fp8_blocks

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "hf" / "deepseek-v3-tiny"

FP8 = ml_dtypes.float8_e4m3fn


def bits(x):
    return np.asarray(x, np.float32).view(np.uint32)


@pytest.mark.parametrize("shape", ["256x384", "130x259", "5x7"])
def test_blocks_dequantize_as_v3s_weight_dequant_kernel_does(shape):
    """V3's `weight_dequant`, run on a GPU: random E4M3 codes (subnormals and
    both zeros among them) under float32 scales over 60 binades, one of them
    2 ** -127 so its products are float32 subnormals, in whole blocks and a
    partial last block in each dimension. Every float32 bit equal."""
    with np.load(Path(__file__).resolve().parent / "fixtures" / "codecs" / "deepseek_kernels.npz") as kernels:
        codes, scales = kernels[f"v3/{shape}/codes"], kernels[f"v3/{shape}/scales"]
        expected = kernels[f"v3/{shape}/dequantized"]

    out = dequantize_fp8_blocks(codes.view(FP8), scales)

    assert np.array_equal(bits(out), bits(expected))


DEEPSEEK_V3 = {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8",
               "weight_block_size": [128, 128]}


def deepgemm():
    """DeepGEMM's casts of the fixture's operands (tools/deepgemm_fp8_reference.py)."""
    with np.load(Path(__file__).resolve().parent / "fixtures" / "codecs" / "deepgemm_fp8.npz") as loaded:
        return dict(loaded)


def decode_e4m3fn(codes):
    """E4M3FN bytes as float32, from their bit fields alone.

    OCP FP8's E4M3: a sign bit, a four-bit exponent biased by seven, three
    mantissa bits, no infinity, and S.1111.111 its only NaN. Spelled out
    here so what a file holds is read by something that shares no code with
    the writer, ml_dtypes and torch alike.
    """
    codes = np.asarray(codes, np.uint8)
    exponent = ((codes >> 3) & 0xF).astype(np.int32)
    mantissa = (codes & 0x7).astype(np.float32)
    magnitude = np.where(exponent == 0, mantissa * np.float32(2.0 ** -9),
                         (np.float32(1.0) + mantissa / np.float32(8.0))
                         * np.exp2((exponent - 7).astype(np.float32)))
    signed = np.where((codes >> 7) == 1, -magnitude, magnitude).astype(np.float32)
    return np.where((exponent == 0xF) & (mantissa == 7), np.float32(np.nan), signed)


def expanded(scale_inv, shape, block):
    """A block scale grid stretched over the elements each scale covers."""
    grid = np.repeat(np.repeat(scale_inv, block, axis=0), block, axis=1)
    return grid[:shape[0], :shape[1]]


# --------------------------------------------------------------------------
# The encoder
# --------------------------------------------------------------------------

@pytest.mark.parametrize("case", ["random/256x384/128", "random/130x259/128", "random/5x7/128",
                                  "random/48x32/16", "random/7x3/2", "bf16/130x259/128"])
@pytest.mark.parametrize("ue8m0", [False, True], ids=["float32-scales", "ue8m0-scales"])
def test_the_encoder_writes_the_upstream_casts_bytes(case, ue8m0):
    """`quantize_fp8_blocks` against DeepGEMM's `per_block_cast_to_fp8`:
    whole blocks and a partial block in each dimension, magnitudes spread
    over 50 binades so no two blocks share a scale, both signed zeros and
    values below the amax floor among the elements, and a bfloat16 weight,
    every code byte and every float32 scale bit equal."""
    reference = deepgemm()
    weight = reference[f"{case}/weight"]
    if case.startswith("bf16"):
        weight = weight.view(ml_dtypes.bfloat16)
    suffix = "/ue8m0" if ue8m0 else ""

    codes, scale_inv = quantize_fp8_blocks(weight, int(case.rsplit("/", 1)[1]), ue8m0=ue8m0)

    assert np.array_equal(codes.view(np.uint8), reference[f"{case}/codes{suffix}"])
    assert np.array_equal(scale_inv.view(np.uint32), reference[f"{case}/scales{suffix}"].view(np.uint32))


# --------------------------------------------------------------------------
# A trained source, back out in the format it came in
# --------------------------------------------------------------------------


def source_tensors(loaded, variables):
    """The dict `Pretrained.save` assembles from the source layouts: source
    names in source orientation, which is where a packer meets an export."""
    mode = loaded.model.layer_scalar
    return {**loaded.retained_tensors,
            **{layout.name: layout.export(variables, mode) for layout in loaded.weight_layouts}}


"""Check 1's declared seeds for the reloaded FP8 model against an independent dequantized-weight forward."""


# --------------------------------------------------------------------------
# The real checkpoint
# --------------------------------------------------------------------------

REPO = "deepseek-ai/DeepSeek-V3"
SHARD = "model-00001-of-000163.safetensors"
# [576, 7168] with a [5, 56] scale: the one projection of the model whose
# rows do not fill their last block.

SOURCES = (("deepseek-ai/DeepSeek-V3", None), ("deepseek-ai/DeepSeek-V3.2-Exp", "ue8m0"))
"""The two released formats, and the `scale_fmt` each config declares. Layer
zero's kv_a_proj lives in the first shard of both."""


