"""Products that round their input rows to the narrow format their release declares (`dew.nn.coded_rows`):
experts' (`Mixture.expert_inputs`) and Linears' (`InputQuantization`), held to vLLM's arithmetic (vllm
627372b04, models/inkling2/nvidia/ops/nvfp4.py, activation.py and moe.py, and
model_executor/layers/quantization/utils/fp8_utils.py) written out here."""

import contextlib
import dataclasses
import functools
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from arm_arithmetic import widened
from contract_support import normal_drawn
from flax import linen as nn
from interop_support import token_draw
from model_support import attending, encoded_form, float64_twin, saved_past_arguments
from moe_support import exchange_read
from reference_error import assert_as_exact, assert_rows_near, equations, with_gradients
from safetensors.numpy import load_file, save_file
from test_inkling2 import FIXTURES, SHAPE, decoded

from dew._cache import INPUT_ROWS
from dew._rime.composites import gemm as rime_gemm, rows as rime_rows
from dew.interop import Pretrained, codecs
from dew.interop.codecs import source_quantization
from dew.interop.decoder_parts import ExportRefused
from dew.interop.drawn import initialized
from dew.interop.sources import load_shards
from dew.mesh import DEFAULT_RULES, mesh_axes
from dew.nn.activations import Situ, gated_hook
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.coded_experts import fp8_experts_product
from dew.nn.coded_rows import (
    RoundedRows,
    coded_rows,
    fp8_bank_product,
    fp8_linear_product,
    fp8_row_codes,
    rows_dot_general,
)
from dew.nn.dense import Dense, DenseGeneral, RuleRefused, column_product
from dew.nn.expert_parameters import EXPERT_AXES, Layered
from dew.nn.expert_routes import Gathered
from dew.nn.kept_slices import Kept, KeptSite
from dew.nn.kernels import bits, coded_launches, formats, gemm, generation, mx_quantize
from dew.nn.kernels.generation import run_precision
from dew.nn.kernels.lowered import read_operations
from dew.nn.kernels.selection import KernelRefused
from dew.nn.moe import (
    EXPERT_PRODUCTS,
    ExpertMLP,
    ExpertProjection,
    expert_dispatch,
    expert_projection,
    inference_exchanges,
)
from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics, RecipeRefused, projection_role
from dew.nn.precision import FP32_SUMS, bf16_logits, fp32_result_dot_general
from dew.nn.protocols import OutputTable
from dew.quantization import QUANTIZATION, InputQuantization, packed_values
from dew.training import Layout, MeshSpec

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
LARGEST = np.finfo(np.float32).max


def rounded(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """vLLM's `_quantize_block` of fp32 `rows`: the codes, the block scales and the rows' own scales, and the
    rows holding a block both of whose codings err alike, to fp32's rounding: the order their errors are
    added in chooses between those."""
    codes, blocks, scales, tied = [], [], [], []
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        for row in rows.astype(np.float32):
            peak = np.max(np.abs(row))
            tied.append(False)
            encode = np.minimum(np.float32(1536) / peak, LARGEST)
            decode, outer = np.float32(1) / encode, peak * np.float32(1 / 1536)
            for block in row.reshape(-1, 16):
                tried = []
                for bound in (6, 4):
                    scale = np.minimum(np.max(np.abs(block)) * (encode * np.float32(1 / bound)),
                                       np.float32(448)).astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
                    taken = block * np.minimum(np.float32(1) / (scale * decode), LARGEST)
                    code = np.asarray(np.abs(taken).astype(ml_dtypes.float4_e2m1fn)).astype(np.float32)
                    code = np.searchsorted(E2M1, np.minimum(code, 6))
                    value = np.copysign(E2M1[code], taken)
                    tried.append((np.sum(np.abs(value * scale * outer - block)),
                                  code | (np.signbit(taken).astype(np.int64) << 3), scale))
                tied[-1] |= bool(np.round(tried[1][0] / tried[0][0], 5) == 1)
                kept = tried[1] if tried[1][0] < tried[0][0] else tried[0]
                codes.append(kept[1])
                blocks.append(kept[2])
            scales.append(outer)
    return (np.array(codes).reshape(rows.shape), np.array(blocks, np.float32).reshape(len(rows), -1),
            np.array(scales, np.float32), np.array(tied))


def _rounded_values(rows, count: int) -> tuple[jax.Array, jax.Array]:
    """The first `count` of `rows` holding no tied block (`rounded`), and their values, in fp32."""
    codes, blocks, scales, tied = rounded(np.asarray(rows.astype(jnp.float32)))
    values = np.where(codes >> 3 != 0, -1.0, 1.0) * E2M1[codes & 7].astype(np.float64)
    values = values * np.repeat(blocks, 16, axis=1) * scales[:, None]
    kept = np.flatnonzero(~tied)[:count]
    assert len(kept) == count, "too few rows hold no tied block"
    return rows[kept], jnp.asarray(values[kept], jnp.float32)


def test_a_rows_nvfp4_codes_are_vllms():
    """Rows of one scale, of scales a block apart by thousands and of zeros take vLLM's codes, block scales
    and row scales, bit for bit."""
    rng = np.random.default_rng(0x46AE)
    rows = rng.standard_normal((24, 64)).astype(np.float32)
    rows[8:16] *= np.repeat(np.exp2(rng.integers(-12, 1, (8, 4))), 16, axis=1).astype(np.float32)
    rows[16:] = np.asarray(jnp.asarray(rows[16:], jnp.bfloat16).astype(jnp.float32))
    rows[-1] = 0
    codes, blocks, scales = jax.jit(bits.nvfp4_rows_coded)(rows)
    expected = rounded(rows)
    np.testing.assert_array_equal(np.asarray(blocks.astype(jnp.float32)), expected[1])
    np.testing.assert_array_equal(np.asarray(scales), expected[2])
    np.testing.assert_array_equal(np.asarray(codes) & 7, expected[0] & 7)
    held = expected[0] & 7 != 0
    np.testing.assert_array_equal((np.asarray(codes) >> 3)[held], (expected[0] >> 3)[held])


@pytest.mark.parametrize('form, block, power', [('fp8', 200, False), ('fp8_128', 128, False),
                                                 ('fp8_128_ue8m0', 128, True), ('fp8_32_ue8m0', 32, True),
                                                 ('mxfp8', 32, True)])
def test_an_fp8_rows_codes_are_vllms(form, block, power):
    """Each block of a row, the last of the channels left, is E4M3 over its largest magnitude's 448th, or the
    power of two at or above it, as vLLM's `_per_token_group_quant_fp8` codes it, magnitudes a row apart by
    thousands and a row of zeros among them, and passes its derivative through: bit for bit in fp32, and from
    bf16 rows, whose values bf16 rounds, to twice bf16's bits."""
    rng = np.random.default_rng(0xF8)
    drawn = (rng.standard_normal((16, 200)) * np.exp2(rng.integers(-9, 9, (16, 1)))).astype(np.float32)
    drawn[-1] = 0

    def restored(x, dtype):
        taken = coded_rows(x, form, dtype)
        whole = taken.values.astype(jnp.float32) + (0 if taken.rest is None else taken.rest)
        return whole if taken.scales is None else whole * taken.scales[:, None]

    for dtype, apart in ((jnp.float32, 1e-6), (jnp.bfloat16, 2.0**-16)):
        rows = np.asarray(jnp.asarray(drawn, dtype).astype(jnp.float32))
        expected = np.zeros_like(rows)
        for at in range(0, rows.shape[1], block):
            held = rows[:, at:at + block]
            scale = np.maximum(np.abs(held).max(1, keepdims=True), np.float32(1e-4)) * np.float32(1 / 448)
            scale = np.exp2(np.ceil(np.log2(scale))) if power else scale
            codes = np.clip(held / scale, -448, 448).astype(ml_dtypes.float8_e4m3fn)
            expected[:, at:at + block] = codes.astype(np.float32) * scale
        taken = np.asarray(jax.jit(restored, static_argnums=1)(rows, dtype))
        if dtype == jnp.float32:
            np.testing.assert_array_equal(taken, expected)
        # Each row over its largest, so a small one is held to its own magnitude.
        peaks = np.maximum(np.max(np.abs(expected), axis=1, keepdims=True), np.finfo(np.float32).tiny)
        assert_rows_near(taken / peaks, expected / peaks, f'{form} from {dtype}', scaled=apart)
        moved = jax.grad(lambda x, dtype=dtype, along=rows: jnp.vdot(restored(x, dtype), along))(
            jnp.asarray(rows))
        # Rounded to the rows' dtype twice, over a row's own scale and back.
        assert_rows_near(np.asarray(moved), rows, f'{form} gradient from {dtype}', scaled=512 * apart)


def test_an_mxfp8_blocks_raised_scale_is_vllms():
    """Each 32 channels' E4M3 codes and E8M0 byte are vLLM's `_mxfp8_block`'s (`ops/mxfp8.py`), bit for bit:
    blocks whose largest lies past 448 of the scale below it, at an exact power of two over 448, and of
    zeros."""
    rng = np.random.default_rng(0x3F8)
    rows = (rng.standard_normal((64, 32)) * np.exp2(rng.integers(-9, 9, (64, 1)))).astype(np.float32)
    rows[0], rows[1] = 0, 448 * np.sign(rows[1])
    share = np.max(np.abs(rows), axis=1) * np.float32(1 / 448)
    stored = ((share.view(np.uint32) + 0x007FFFFF) & 0x7F800000) >> 23
    codes = np.clip(rows * np.exp2(127.0 - stored)[:, None], -448, 448).astype(ml_dtypes.float8_e4m3fn)
    taken, scales = jax.jit(mx_quantize.raised_coded)(rows)
    np.testing.assert_array_equal(np.asarray(scales)[:, 0], stored)
    np.testing.assert_array_equal(np.asarray(taken).astype(np.float32), codes.astype(np.float32))


def _fp8_product(x, kernel, form: str):
    """vLLM's product of FP8 rows (`fp8_utils.py`): `x` `[..., rows, depth]` coded as an FP8 release's
    `act_quant` codes it, each block's codes times its channels of `kernel` `[..., depth, width]` summed in at
    least fp32, times the block's fp32 scale, and the blocks' sums added; the rounding passed straight
    through."""
    wide = jnp.promote_types(x.dtype, jnp.float32)
    _, *stated = form.split('_')
    power, depth = 'ue8m0' in stated, x.shape[-1]
    block = int(stated[0]) if stated and stated[0].isdigit() else depth
    given, kernel = x.astype(wide), kernel.astype(wide)
    summed, taken = 0, []
    for at in range(0, depth, block):
        held = jax.lax.stop_gradient(given[..., at:at + block])
        scale = jnp.maximum(jnp.max(jnp.abs(held), -1, keepdims=True), np.float32(1e-4)) * np.float32(1 / 448)
        scale = jnp.exp2(jnp.ceil(jnp.log2(scale))) if power else scale
        codes = jnp.clip(held / scale, -448, 448).astype(jnp.float8_e4m3fn).astype(wide)
        summed = summed + codes @ kernel[..., at:at + block, :] * scale.astype(wide)
        taken.append(codes * scale.astype(wide))
    # The value's, moved as the rounded rows' product moves, each row's own direction in place of its codes'.
    moving = (given + jax.lax.stop_gradient(jnp.concatenate(taken, axis=-1) - given)) @ kernel
    return moving + jax.lax.stop_gradient(summed - moving)


BF16_ALGORITHM = ((jax.lax.DotAlgorithmPreset.BF16_BF16_F32, None), ('BF16_BF16_F32', None),
                  (None, 'BF16_BF16_F32'))
"""A bf16 product's algorithm as a layer states it, by its preset or its name, and as its run does."""


class _Linears(nn.Module):
    """A Linear, and one of four batches of its own, of the same rows: Dew's, then flax's."""

    owned: tuple[str, Callable] | None = None
    """The field that gives each layer a product of its own, and that product."""

    @nn.compact
    def __call__(self, x):
        held = {'use_bias': False, 'dtype': jnp.bfloat16, 'param_dtype': jnp.bfloat16,
                **({} if self.owned is None else dict([self.owned]))}
        batches = x.reshape(4, -1, x.shape[-1])
        return tuple(out for plain, grouped, owner in ((Dense, DenseGeneral, 'dew'),
                                                       (nn.Dense, nn.DenseGeneral, 'flax'))
                     for out in (plain(48, name=f'{owner}_plain', **held)(x), grouped(
                         24, axis=-1, batch_dims=(0,), name=f'{owner}_grouped', **held)(batches)))


@dataclasses.dataclass(frozen=True)
class _Summed:
    """A product of a caller's own that states no more than `precision.SumsWide` asks."""

    product: Callable
    asked: None = None

    def __call__(self, *operands, **options):
        return self.product(*operands, **options)

    def unrounded(self):
        return self.product


@pytest.mark.parametrize('form', ['fp8', 'fp8_128', 'fp8_128_ue8m0'])
def test_a_bf16_linear_takes_its_fp8_rows_scales_on_its_fp32_sums(form):
    """A bf16 Linear whose release declares its inputs FP8, and one in batches of its own (DeepSeek-V4's
    grouped output projection), Dew's or flax's, with their gradients, on par with each block's fp32 sum of
    the codes' products times its fp32 scale (check 1), as vLLM's FP8 products take it. Two terms that cancel
    over the codes leave what those leave, where values rounded to bf16 first left 0.09. A layer's own
    product that states its sums (`SumsWide`) scales those, and one that is a quantizer's class, or a
    callable that states none, is refused."""
    record = InputQuantization(sites=tuple((f'{owner}_{layer}', 'fp8_rows') for owner in ('dew', 'flax')
                                           for layer in ('grouped', 'plain')), rows=form)

    def dew(x, plain, grouped, owned=None):
        kernels = {f'{owner}_{layer}': {'kernel': kernel} for owner in ('dew', 'flax')
                   for layer, kernel in (('plain', plain), ('grouped', grouped))}
        return record.apply(_Linears(owned)).apply({'params': kernels, QUANTIZATION: record.declared()}, x)

    def stated(x, plain, grouped):
        return 2 * (_fp8_product(x, plain, form).astype(x.dtype),
                    _fp8_product(x.reshape(4, -1, x.shape[-1]), grouped, form).astype(x.dtype))

    drawn = normal_drawn(0xF8D, (12, 300), (300, 48), (4, 300, 24), (12, 48), (4, 3, 24), dtype=jnp.bfloat16)

    def draw(seed):
        *operands, first, second = drawn(seed)
        return (*operands, 2 * (first, second))

    assert_as_exact(jax.jit(with_gradients(dew)), jax.jit(with_gradients(stated)), draw,
                    f'a Linear of {form} rows', seeds=16)
    operands, sums = draw(0)[:3], fp32_result_dot_general()
    for one, other in zip(dew(*operands, owned=('dot_general', _Summed(sums))),
                          dew(*operands, owned=('dot_general', sums)), strict=True):
        assert jnp.asarray(one).dtype == jnp.float32
        np.testing.assert_array_equal(one, other)
    for owned in (('dot_general_cls', lambda: jax.lax.dot_general),
                  ('dot_general', lambda *operands, **options: jax.lax.dot_general(*operands, **options))):
        with pytest.raises(ValueError):
            dew(*draw(0)[:3], owned=owned)
    # Multiplied in bf16 by the layer's dtype, and by the algorithm a layer or its run names.
    for dtype, asked, run in ((jnp.bfloat16, None, None), *((jnp.float32, *each) for each in BF16_ALGORITHM)):
        x = jnp.zeros((1, 256), dtype).at[0, :2].set(jnp.asarray([1, 220 / 2048], dtype))
        kernel = jnp.zeros((256, 1), dtype).at[:2, 0].set(jnp.asarray([-48, 448], dtype))
        with contextlib.nullcontext() if run is None else run_precision(Numerics(matmul=run)):
            out = rows_dot_general(form, None, x, kernel, (((1,), (0,)), ((), ())), precision=asked)
        assert_rows_near(np.asarray(out.astype(jnp.float32)), np.asarray(_fp8_product(x, kernel, form)),
                         f'{form} terms that cancel, {dtype}', scaled=2.0**-10)


@pytest.mark.parametrize('form, fits', [('fp8', False), ('fp8_128', False), ('fp8_128_ue8m0', True)])
def test_a_bf16_head_of_rounded_rows_scores_as_its_output_table_does(form, fits):
    """A bf16 decoder's untied head whose input its source rounds computes the same logits whichever reads
    them: its own call, a sampler's, or its output table, a loss's. Neither rounds the states or the fp32
    logits to bf16, as the head of an unmarked decoder does its own, unless a precision names the bf16
    algorithm: rows at powers of two are bf16 numbers, and both take it as an unmarked head does; rows at
    fp32 scales are not, and both refuse it."""
    model = CausalTransformer(emb_features=256, num_heads=2, num_layers=1, vocab_size=96, max_seq_len=16,
                              tie_embeddings=False, dtype='bfloat16')
    record = InputQuantization(sites=(('lm_head', 'fp8_rows'),), rows=form)
    variables = initialized(model, jax.random.key(0))
    marked, held = record.apply(model), {**variables, QUANTIZATION: record.declared()}
    hidden = jnp.asarray(np.random.default_rng(0xEAD).standard_normal((3, 5, 256)), jnp.bfloat16)
    called = jnp.asarray(marked.apply(held, hidden, method='logits_from_hidden'))
    table = marked.apply(held, method='output_table')
    assert isinstance(table, OutputTable)
    assert called.dtype == jnp.float32 and np.any(called != called.astype(jnp.bfloat16).astype(jnp.float32))
    stated = _fp8_product(hidden, variables['params']['lm_head']['kernel'], form)
    for scored in (called, table.logits(hidden)):
        assert_rows_near(np.asarray(scored).reshape(-1, 96), np.asarray(stated).reshape(-1, 96),
                         f'a head of {form} rows', scaled=1e-5)
    for asked, run in BF16_ALGORITHM:
        named = record.apply(model.clone(precision=asked))
        for operands, method in (((hidden,), 'logits_from_hidden'), ((), 'output_table')):
            with (contextlib.nullcontext() if run is None else run_precision(Numerics(matmul=run)),
                  contextlib.nullcontext() if fits else pytest.raises(ValueError)):
                found = named.apply(held, *operands, method=method)
                scored = found.logits(hidden) if isinstance(found, OutputTable) else jnp.asarray(found)
                rounded_once = bf16_logits(jnp.asarray(stated, jnp.float32).reshape(scored.shape))
                assert_rows_near(np.asarray(scored).reshape(-1, 96), np.asarray(rounded_once).reshape(-1, 96),
                                 f'a bf16 head of {form} rows', scaled=2.0**-7)
                assert np.all(scored == scored.astype(jnp.bfloat16).astype(jnp.float32))


def _coded_values(rows, form: str):
    """`rows` `[..., depth]` rounded as vLLM rounds an expert's inputs (`rounded`, in at least fp32): NVFP4,
    a row's scale its largest over 1536 and each sixteen's an E4M3 one taking its largest to six or, where
    that errs less, to four; or MXFP8, each 32 under the power of two at or above its largest's 448th."""
    wide = jnp.promote_types(rows.dtype, jnp.float32)
    given = rows.astype(wide)

    def largest(values):
        peak = jnp.max(jnp.abs(values), axis=-1, keepdims=True)
        return jnp.where(peak > 0, peak, 1)

    if form == 'mxfp8':
        blocks = given.reshape(*given.shape[:-1], -1, 32)
        mantissa, exponent = jnp.frexp(largest(blocks) / 448)
        scale = jnp.ldexp(jnp.ones((), wide), exponent - (mantissa == 0.5))
        codes = jnp.clip(blocks / scale, -448, 448).astype(jnp.float8_e4m3fn).astype(wide)
        return (codes * scale).reshape(given.shape)
    blocks, row = given.reshape(*given.shape[:-1], -1, 16), largest(given)[..., None] / 1536

    def taken_to(bound):
        tallest = jnp.max(jnp.abs(blocks), axis=-1, keepdims=True)
        scale = jnp.minimum(tallest / (row * bound), 448).astype(jnp.float8_e4m3fn).astype(wide) * row
        codes = jnp.clip(blocks / jnp.where(scale > 0, scale, 1), -6, 6).astype(jnp.float4_e2m1fn)
        values = codes.astype(wide) * scale
        return values, jnp.sum(jnp.abs(values - blocks), axis=-1, keepdims=True)

    tried, losses = (jnp.stack(each) for each in zip(taken_to(6), taken_to(4), strict=True))
    nearest = jnp.argmin(losses, axis=0, keepdims=True)
    return jnp.take_along_axis(tried, nearest, axis=0)[0].reshape(given.shape)


GATE_CAP, UP_CAP = 4.0, 25.0
"""The caps of the SiTU gating Inkling 2's experts, the release that stores NVFP4 or MXFP8 banks."""


def _experts(form: str, x, weights, indices, gate, up, down, coded=None, *, down_rounded: bool = True):
    """vLLM's quantized experts: each token's row rounded once, its gate and up products in its dtype, the
    gated activation rounded again (read as it is where not `down_rounded`: a release storing its down
    projections unconverted), and the down rows summed in fp32. Inkling 2's, SiTU's, take the routing
    weight in fp32, round to the rows' dtype and are coded from that (activation.py's `_situ`, line 79:
    `(((gate * sigmoid) * up) * gamma).to(tl.bfloat16)`); an FP8 release's are SwiGLU's, weighed after. An
    NVFP4 row's values follow its weight, their scale its own largest's, so the weight's derivative is their
    product; MXFP8's do not, and it passes through their rounding. `coded` are the tokens' values where vLLM's
    own fp32 arithmetic decides them (`rounded`): a bf16 row often lies midway between two NVFP4 codes, where
    another order of the same divisions takes the other, six times the gradient's rounding."""
    wide = functools.partial(jnp.asarray, dtype=jnp.promote_types(x.dtype, jnp.float32))

    def product(rows, kernels, coded=None):
        if form.startswith('fp8'):
            return _fp8_product(rows[:, None], kernels, form)[:, 0].astype(x.dtype)
        # A derivative passes the rounding straight through.
        given, held = wide(rows), jax.lax.stop_gradient
        taken = held(_coded_values(rows, form) if coded is None else coded) + (given - held(given))
        return jnp.einsum('...d,...dn->...n', taken, wide(kernels)).astype(x.dtype)

    rows, coded = (None if each is None else jnp.repeat(wide(each), indices.shape[1], axis=0)
                   for each in (x, coded))
    chosen, weight = indices.reshape(-1), wide(weights).reshape(-1, 1)
    gates, ups = (wide(product(rows, bank[chosen], coded)) for bank in (gate, up))
    if form.startswith('fp8'):
        hidden, landed = jax.nn.silu(gates) * ups, weight
    else:
        gated = GATE_CAP * jnp.tanh(gates / GATE_CAP) * jax.nn.sigmoid(gates)
        hidden = gated * (UP_CAP * jnp.tanh(ups / UP_CAP))
        if form == 'mxfp8':
            hidden, landed = hidden * weight, jnp.ones_like(weight)
        else:
            taken = jax.lax.stop_gradient(weight)
            hidden, landed = hidden * taken, weight / taken
    hidden = hidden.astype(x.dtype)
    lowered = (product(hidden, down[chosen]) if down_rounded
               else jnp.einsum('...d,...dn->...n', wide(hidden), wide(down[chosen])).astype(x.dtype))
    out = (wide(lowered) * landed).reshape(*indices.shape, -1)
    return jnp.sum(out, axis=1).astype(x.dtype)


@pytest.mark.parametrize('form, held, routed_by', [
    ('nvfp4', 'dense', 'global'), ('nvfp4', 'packed', 'global'), ('nvfp4', 'launched', 'global'),
    ('fp8_128', 'dense', 'global'), ('mxfp8', 'dense', 'global'), ('mxfp8', 'dense', 'capacity'),
    ('mxfp8', 'launched', 'global'), ('mxfp8', 'launched', 'global, each projection named'),
    ('mxfp8', 'release', 'global'), ('nvfp4', 'release', 'global'), *(
        pytest.param(form, held, 'exchange', marks=pytest.mark.mesh(devices=2))
        for form, held in (('mxfp8', 'dense'), ('mxfp8', 'launched'), ('nvfp4', 'launched'))),
    *(pytest.param('mxfp8', 'launched', routed, marks=pytest.mark.mesh(devices=2))
      for routed in ('tensor', 'tensor, each projection named', 'own experts')),
    pytest.param('mxfp8', 'launched', 'own experts and tensor', marks=pytest.mark.mesh(devices=4)),
    pytest.param('mxfp8', 'launched', 'own experts of split rows', marks=pytest.mark.mesh(devices=4))])
def test_an_expert_layer_rounds_its_inputs_as_vllm_does(form, held, routed_by):
    """A layer whose release declares its experts' inputs quantized, its banks dense or packed as the release
    stores them, on par with vLLM's arithmetic (check 1). A scale of a row's own largest follows its routing
    weight, which the combine takes; MXFP8's powers of two do not, so the hidden rows take it before their
    rounding: the rows on their device, under a capacity or none, exchanged between two, the hidden features
    split by a tensor axis into shares of whole blocks, whose down sums are added before they round, or rows
    no batch axis divides, every device's whole, each device projecting its own experts' under an expert
    axis, alone or beside a tensor axis, or rows the expert axis splits beside an fsdp axis splitting the
    experts too, each device projecting its own rows' routes to its own experts over fsdp, their routing
    weights handed in beside them.
    An FP8 row has two blocks of a scale each. On a Blackwell the packed layer's products are `launched` over
    its rows' codes (`coded_launches.CODED`), here as those launches' own meaning. A packed layer's input and
    routing weights take their gradients either way, each token's routes summed wide and rounded once. Its
    format named for each of its projections alike is its one format, launched and split alike. Over an FP8
    release's banks, whose steps no such row's blocks are (`coded_rows.codes_take`), its rows multiply the
    release's values, as a dense bank's do."""
    # Six routes a token: added in bfloat16, their cotangents' roundings show past the check.
    experts, width, inner, chosen = 8, 256, 256, 6
    # Rows no batch axis divides, or that the expert axis alone does beside fsdp.
    tokens = {'own experts': 47, 'own experts and tensor': 47, 'own experts of split rows': 46}.get(
        routed_by, 48)
    named, routed_by = routed_by.endswith('each projection named'), routed_by.split(',')[0]
    forms = dict.fromkeys(('gate_proj', 'up_proj', 'down_proj'), form) if named else form
    layer = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, input_format=forms,
                      activation='swiglu' if form.startswith('fp8') else Situ(GATE_CAP, UP_CAP),
                      dtype=jnp.bfloat16, dispatch='exchange' if routed_by == 'exchange' else 'global',
                      capacity_factor=float(experts) if routed_by == 'capacity' else None)
    choice = np.random.default_rng(3)
    indices = jnp.asarray(np.stack([choice.permutation(experts)[:chosen] for _ in range(tokens)]), jnp.int32)
    routed = jnp.asarray(choice.dirichlet(np.ones(chosen), tokens), jnp.float32)
    # Eight tokens over, as a row in a hundred holds a tied block.
    drawn = normal_drawn(0xC0DE, (tokens + 8, width), (experts, width, inner), (experts, width, inner),
                         (experts, inner, width), (tokens, width), dtype=jnp.bfloat16)

    def draw(seed):
        x, *kernels, moved = drawn(seed)
        pack = {'nvfp4': formats.NvFp4.quantized, 'mxfp8': formats.MxFp8Bank.of}.get(form)
        if held == 'release':
            rng = np.random.default_rng([0xF8, seed])
            banks = [_scaled_bank(rng, *kernel.shape[1:], experts) for kernel in kernels]
            values = [_values(bank, jnp.bfloat16).astype(jnp.bfloat16) for bank in banks]
        else:
            banks = kernels if held == 'dense' else [pack(each) for each in kernels]
            values = kernels if held == 'dense' else [packed_values(bank) for bank in banks]
        x, coded = _rounded_values(x, tokens) if form == 'nvfp4' else (x[:tokens], None)
        return x, routed, banks, [*values, coded], moved

    def pulled(fn):
        def run(x, routed, banks, values, moved):
            if held in ('dense', 'release'):
                return fn(x, routed, banks, values)
            out, pull = jax.vjp(lambda x, routed: fn(x, routed, banks, values), x, routed)
            return out, *pull(moved)
        return run

    def dew(x, routed, banks, values):
        del values
        kernels = {name: {'kernel': bank} for name, bank in zip(
            ('gate_proj', 'up_proj', 'down_proj'), banks, strict=True)}
        return layer.apply({'params' if held == 'dense' else QUANTIZATION: kernels}, x, routed, indices)

    def stated(x, routed, banks, values):
        del banks
        return _experts(form, x, routed, indices, *values)

    axes = {'exchange': {'expert': 2}, 'tensor': {'tensor': 2}, 'own experts': {'expert': 2},
            'own experts and tensor': {'expert': 2, 'tensor': 2},
            'own experts of split rows': {'expert': 2, 'fsdp': 2}}.get(routed_by, {'expert': 1})
    devices = int(np.prod(list(axes.values())))
    mesh = MeshSpec(**axes).build(jax.devices()[:devices])
    with (jax.set_mesh(mesh) if devices > 1 else contextlib.nullcontext(),
          nn.logical_axis_rules(DEFAULT_RULES),
          generation.assumed('sm103') if held == 'launched' else contextlib.nullcontext()):
        assert _rows_coded(jax.make_jaxpr(dew)(*draw(0)[:-1])) == (2 if held == 'launched' else 0)
        if held in ('packed', 'launched') and routed_by == 'global':
            # Read through each token's own rows, its routes' cotangents land by no scatter: read off the
            # lowered program, which holds the bodies a trace's primitives keep to themselves.
            read = read_operations(jax.jit(pulled(dew)).lower(*draw(0)), exchange_read)
            shapes = {(name, tuple(shape)) for name, shape, *_ in (each for each in read if len(each) > 1)
                      if name in ('float scatter', 'rows gathered')}
            assert ('rows gathered', (tokens * chosen, width)) in shapes, shapes
            assert ('float scatter', (tokens, width)) not in shapes, shapes
        assert_as_exact(jax.jit(pulled(dew)), jax.jit(pulled(stated)), draw,
                        f'{form} experts, {held}, {routed_by}{", named" if named else ""}', seeds=16)


def test_a_quantize_launchs_kept_and_decoded_outputs_follow_its_scale_rule():
    """What `rime.block_quantize` stores past its codes at the scales vLLM's experts take: the hidden rows
    its prologue formed, beside NVFP4's codes at each row's own scale, and MXFP8's values decoded at the power
    of two its codes were made at."""
    gate, up = normal_drawn(0x4EE7, (8, 64), (8, 64), dtype=jnp.bfloat16)(0)
    pair = jnp.concatenate([gate, up], axis=1)
    formed = (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(jnp.bfloat16)
    program = coded_launches._hidden_program(gated_hook('swiglu'), None, (8, 64))
    assert not isinstance(program, str), program
    given = functools.partial(rime_rows.block_quantize, pair, prologue=program.text, input_parts=2)
    *coded, kept = given(format='nvfp4', per_row_46_mae=True, kept_dtype=jnp.bfloat16)
    alone = given(format='nvfp4', per_row_46_mae=True)
    np.testing.assert_array_equal(kept.astype(jnp.float32), formed.astype(jnp.float32))
    for one, other in zip(coded, alone, strict=True):
        np.testing.assert_array_equal(one, other)
    codes, scales = given(format='mxfp8', ceil_pow2_scale=True)
    decoded, = given(format='mxfp8', ceil_pow2_scale=True, decoded_dtype=jnp.float32)
    by = jnp.repeat(2.0 ** (scales.astype(jnp.float32) - 127), 32, axis=1)
    np.testing.assert_array_equal(decoded, codes.astype(jnp.float32) * by)


def _rows_coded(graph) -> int:
    """The launches of a traced program that code rows: an expert layer's tokens, and its hidden rows."""
    return sum(each.primitive.name == 'composite' and each.params['name'] == 'rime.block_quantize'
               for each in equations(graph))


def test_every_expert_layer_of_a_served_release_launches_over_its_rows_codes():
    """Inkling 2's release as a packed load holds it, its NVFP4 layers and its last MXFP8 ones, decoding as a
    server traces it: on a Blackwell each layer of its prefill and of its step, in every pass of its loop,
    codes its tokens and its hidden rows in a launch each. One its launches do not take computes the same over
    its rows' values, which no comparison of numbers tells."""
    loaded = Pretrained.load(FIXTURES / 'inkling2-tiny-nvfp4', dtype='bfloat16', packed_weights=True)
    text = json.loads((FIXTURES / 'inkling2-tiny-nvfp4' / 'config.json').read_text())['text_config']
    loop = text['loop_config']
    runs = text['num_hidden_layers'] + (loop['num_passes'] - 1) * (loop['core_end'] - loop['core_start'])
    with generation.assumed('sm103'), inference_exchanges():
        graph = jax.make_jaxpr(lambda ids: decoded(loaded.model, loaded.variables, ids))(
            jnp.zeros(SHAPE, jnp.int32))
    # Two launches a layer's run, in two programs: the prefill and the step.
    assert _rows_coded(graph) == 2 * 2 * runs


def test_an_mxfp8_expert_codes_its_weighed_activation_as_its_release_does():
    """An activation times its routing weight rounds to bfloat16 and is coded from that, as vLLM's `_situ`
    does (activation.py, line 79): just below the midpoint of two codes in fp32, it lands on the midpoint and
    takes the even one above, where a coding of the fp32 value takes the one below."""
    layer = ExpertMLP(num_experts=2, hidden_features=32, out_features=32, input_format='mxfp8',
                      dtype=jnp.bfloat16)
    bank = jnp.zeros((2, 32, 32), jnp.bfloat16)
    kernels = {'gate_proj': bank.at[0, 0, :2].set(1), 'down_proj': bank.at[0, 0, 0].set(1),
               'up_proj': bank.at[0, 0, :2].set(jnp.asarray([1, 256], jnp.bfloat16))}
    x = jnp.zeros((2, 32), jnp.bfloat16).at[:, 0].set(1)
    weights = jnp.full((2, 1), 0.004633) / jax.nn.silu(1.0)
    variables = {'params': {name: {'kernel': each} for name, each in kernels.items()}}
    out = jax.jit(layer.apply)(variables, x, weights, jnp.zeros((2, 1), jnp.int32))
    np.testing.assert_array_equal(np.asarray(out.astype(jnp.float32))[:, 0], 1.25 * 2.0**-8)


@pytest.mark.mesh(devices=2)
def test_rows_exchanged_as_mxfp8_codes_reach_mxfp8_experts_with_their_routing_weights():
    """An exchange stated to carry its rows as MXFP8 codes gives experts that weigh their hidden rows the
    output it gives with the rows carried whole, over rows the codes hold exactly."""
    draw = np.random.default_rng(0x81FE)
    x = mx_quantize.decoded(jnp.asarray(draw.standard_normal((8, 64)), jnp.float32), dtype=jnp.bfloat16)
    kernels = tuple(jnp.asarray(draw.standard_normal((4, *sides)), jnp.bfloat16)
                    for sides in ((64, 32), (64, 32), (32, 64)))
    indices = jnp.asarray(np.stack([draw.permutation(4)[:2] for _ in range(8)]), jnp.int32)
    weights = jnp.asarray(draw.dirichlet(np.ones(2), 8), jnp.float32)
    project = ExpertProjection('auto', None, jnp.bfloat16, (False,) * 3, activation='swiglu',
                               swiglu_limit=None, input_format='mxfp8')

    def exchanged(wire):
        return jax.jit(lambda x, weights, kernels: expert_dispatch(
            project, x, indices, kernels, tuple(EXPERT_AXES.values()), num_experts=4, dispatch='exchange',
            output_dtype=jnp.bfloat16, input_weights=weights, gathered_project=project, combined=True,
            wire=wire, wire_dtype=jnp.bfloat16)[0])(x, weights, kernels)

    with (jax.set_mesh(MeshSpec(expert=2).build(jax.devices()[:2])), nn.logical_axis_rules(DEFAULT_RULES),
          inference_exchanges()):
        carried, whole = exchanged('mxfp8'), exchanged(None)
    np.testing.assert_array_equal(*(np.asarray(out.astype(jnp.float32)) for out in (carried, whole)))


def test_the_experts_an_adapter_trains_whole_weigh_their_mxfp8_rows_too():
    """A draw's rows parted between the banks and the experts an adapter trains whole (`beside_kept`) carry
    their routing weights into each run, whose hidden rows take them before MXFP8 rounds them: every row's
    output is the one the banks holding those experts' matrices give it."""
    rng = np.random.default_rng(0x6E97)
    tokens, gate, up, down, own = (jnp.asarray(rng.standard_normal(shape), jnp.float32) for shape in (
        (5, 64), (4, 64, 96), (4, 64, 96), (4, 96, 64), (2, 64, 96)))
    sizes, ids = jnp.asarray([3, 2, 0, 4], jnp.int32), jnp.asarray([0] * 3 + [1] * 2 + [3] * 4, jnp.int32)
    rows = Gathered(tokens, jnp.asarray(rng.integers(0, 5, 9), jnp.int32), None,
                    weights=jnp.asarray(rng.uniform(0.05, 1, 9), jnp.float32))
    plain = ExpertProjection('auto', None, jnp.float32, (False,) * 3, activation='swiglu', swiglu_limit=None,
                             input_format='mxfp8')
    site = KeptSite.of((Kept((0, 3), own), None, None), 4)
    with inference_exchanges():
        found, _ = dataclasses.replace(plain, kept=site)(rows, sizes, ids, (gate, up, down, own))
    wanted, _ = plain(rows, sizes, ids, (gate.at[jnp.asarray([0, 3])].set(own), up, down))
    assert_rows_near(np.asarray(found), np.asarray(wanted), 'kept experts of MXFP8 rows', scaled=1e-6)


def test_a_rounded_row_passes_its_derivatives_through():
    """The rounding's derivative is the row's own: an expert's product of the rounded rows moves as its
    product of the rows does, a row of zeros' too, and the derivative along them of the gradient of its
    squares is twice theirs, as the rule declares at every order. Each expert's matrix turns a row's channels
    alone, so its product of a row is the row."""
    x, moved = normal_drawn(0x57E, (12, 64), (12, 64), dtype=jnp.float32)(0)
    x = x.at[3].set(0)
    turns, sizes = (5, 0, 17), jnp.asarray([4, 3, 5], jnp.int32)
    kernels = jnp.asarray(np.stack([np.roll(np.eye(64), turn, axis=1) for turn in turns]), jnp.float32)
    turned = np.stack([np.roll(row, turn) for row, turn in zip(
        np.asarray(moved), np.repeat(turns, sizes), strict=True)])
    for form in ('nvfp4', 'mxfp8', 'fp8'):
        def product(x, form=form):
            taken = coded_rows(x, form, x.dtype)
            return expert_projection(taken.values, kernels, sizes, x.dtype, 'auto', None,
                                     row_scales=taken.scales)

        _, passed = jax.jvp(product, (x,), (moved,))
        assert_rows_near(np.asarray(passed), turned, f'{form} tangent', scaled=1e-6)
        _, pull = jax.vjp(product, x)
        assert_rows_near(np.asarray(pull(jnp.asarray(turned))[0]), np.asarray(moved), f'{form} gradient',
                         scaled=1e-6)
        _, twice = jax.jvp(jax.grad(lambda x, f=product: jnp.sum(f(x) ** 2)), (x,), (moved,))
        assert_rows_near(np.asarray(twice), 2 * np.asarray(moved), f'{form} second order', scaled=1e-6)


@pytest.mark.parametrize('tiled', [False, True], ids=['rows', 'tiles'])
@pytest.mark.parametrize('form', ['nvfp4', 'mxfp8'])
def test_two_coded_halves_of_a_bank_multiply_as_each_does_alone(form, tiled):
    """A grouped product over a gate and an up bank coded apart (`b_parts=2`), each with its own block scales
    in rows or in tiles, is each bank's product side by side, bit for bit, its rows gathered."""
    x, *banks = normal_drawn(0xB2, (20, 256), (3, 128, 256), (3, 128, 256), dtype=jnp.bfloat16)(0)
    quantize = functools.partial(rime_rows.block_quantize, format=form,
                                 tensor_scale=1 / 64 if form == 'nvfp4' else None)
    rows, row_scales = quantize(x)
    (gate, gate_scales), (up, up_scales) = map(quantize, banks)
    if tiled:
        gate_scales, up_scales = map(formats.scales_tiled, (gate_scales, up_scales))
    table = jnp.asarray(np.random.default_rng(5).integers(0, 20, 36), jnp.int32)
    multiply = functools.partial(rime_gemm.grouped_gmm, scale_mode=f'block_scaled_{form}',
                                 gather_mode='gathered_rows', output_dtype=jnp.bfloat16)
    offsets = jnp.asarray([0, 9, 9, 36], jnp.int32)
    both = multiply(rows, gate, offsets, row_scales, gate_scales, up_scales, table, w1=up)
    alone = [multiply(rows, bank, offsets, row_scales, scales, table)
             for bank, scales in ((gate, gate_scales), (up, up_scales))]
    np.testing.assert_array_equal(np.asarray(both, np.float32),
                                  np.asarray(jnp.concatenate(alone, axis=1), np.float32))


@attending('reference')
def test_a_load_rounds_its_experts_inputs_as_the_release_declares(tmp_path):
    """ModelOpt's NVFP4 states inputs quantized as the weights are, so each layer rounds its experts' to its
    own banks' format. Cleared, the model reads them as they are, and its release says so (W4A16_NVFP4, the
    same tensors), which loads as it computes. One rounding to a format no config states is refused its
    release."""
    declared = Pretrained.load(FIXTURES / 'inkling2-tiny-nvfp4', dtype='float32')
    stored, mixture = load_shards(FIXTURES / 'inkling2-tiny-nvfp4'), declared.model.mixture
    assert mixture.expert_inputs == tuple(
        'nvfp4' if f'model.llm.layers.{index}.mlp.experts.w13_weight_amax' in stored else 'mxfp8'
        for index in range(declared.model.num_layers))
    assert set(mixture.expert_inputs) == {'nvfp4', 'mxfp8'}
    ids = jnp.asarray(np.random.default_rng(0).integers(0, 64, (2, 12)), jnp.int32)
    cleared, other = (dataclasses.replace(declared, model=declared.model.clone(
        mixture=dataclasses.replace(mixture, expert_inputs=form))) for form in (None, 'mxfp8'))
    cleared.save(tmp_path / 'cleared')
    alone = Pretrained.load(tmp_path / 'cleared', dtype='float32')
    assert alone.model.mixture.expert_inputs is None
    rounding, clear, read = (np.asarray(each.model.apply(each.variables, ids))
                             for each in (declared, cleared, alone))
    np.testing.assert_array_equal(clear, read)
    assert np.any(rounding != clear)
    for written in (declared.export(), load_shards(tmp_path / 'cleared')):
        assert set(written) == set(stored)
    with pytest.raises(ExportRefused):
        other.export()


TOKEN = {'num_bits': 8, 'type': 'float', 'strategy': 'token', 'symmetric': True, 'dynamic': True}
"""compressed-tensors' FP8_DYNAMIC inputs: one scale a token, formed as the model runs."""


def released(source, directory):
    """The release at `source` copied to `directory` as it declares its inputs rounded: a compressed-tensors
    one a token's at one scale (`TOKEN`), and DeepSeek-V4's stored as its Base releases are, every
    projection in FP8 blocks (`codecs.deepseek_v4`), its grouped one among them."""
    shutil.copytree(source, directory)
    config = json.loads((directory / 'config.json').read_text())
    if config['model_type'] == 'deepseek_v4':
        weights = directory / 'model.safetensors'
        tensors, blocks = load_file(weights), codecs.deepseek_v4(128, fp4_experts=False)
        converted = [name for name, tensor in tensors.items() if tensor.ndim == 2 and name.endswith('.weight')
                     and name.startswith(('layers.', 'mtp.')) and not name.endswith('.gate.weight')]
        save_file(encoded_form(blocks, tensors, converted), weights)
        config |= {'expert_dtype': 'fp8', 'quantization_config': {
            'quant_method': 'fp8', 'fmt': 'e4m3', 'activation_scheme': 'dynamic', 'scale_fmt': 'ue8m0',
            'weight_block_size': [128, 128]}}
    for group in config['quantization_config'].get('config_groups', {}).values():
        group['input_activations'] = TOKEN
    (directory / 'config.json').write_text(json.dumps(config))
    return directory


@attending('reference')
@pytest.mark.parametrize('source, form', [('hf/minimax-m2-fp8-tiny', 'fp8_128'),
                                          ('hf/deepseek-v4-tiny', 'fp8_128_ue8m0'),
                                          ('codecs/storage/fp8', 'fp8')])
def test_a_load_rounds_the_fp8_inputs_its_release_declares(source, form, tmp_path):
    """An fp8 release of dynamic activations, and a compressed-tensors one of dynamic FP8 a token, round the
    inputs of every weight they store in FP8 as the model runs, experts' and Linears', and no other's. Loaded
    on its weights alone it rounds none. Either writes a release of the same tensors that loads as it
    computes, and one that rounds some of them alone, which no config states, is refused."""
    directory = released(FIXTURES.parent / source, tmp_path / 'source')
    stored = load_shards(directory)
    scaled = [name for name in stored if name.endswith(('.weight_scale_inv', '.weight_scale', '.scale'))]
    linears = [name for name in scaled if '.experts.' not in name]
    declared, alone = (Pretrained.load(directory, dtype='float32', unrounded_inputs=unrounded)
                       for unrounded in (False, True))
    assert len(jax.tree.leaves(declared.variables[QUANTIZATION])) == len(linears) > 0
    assert QUANTIZATION not in alone.variables
    if len(linears) < len(scaled):
        assert (declared.model.expert_inputs, alone.model.expert_inputs) == (form, None)
        with pytest.raises(ExportRefused):
            dataclasses.replace(declared, model=declared.model.with_expert_inputs({})).export()
        # The same rounding stated projection by projection releases as the one format does.
        named = dataclasses.replace(declared, model=declared.model.with_expert_inputs(dict.fromkeys(
            declared.model.sparse_layers, dict.fromkeys(('gate_proj', 'up_proj', 'down_proj'), form))))
        assert set(named.export()) == set(stored)

        def specs(model):
            types = model.per_layer_types
            return model.layer_specs(types, model.layer_kinds(types), model.layer_mixer)

        # One spelling a layer: its spec, so the runs its layers scan in, the one format's.
        assert specs(named.model) == specs(declared.model)
    ids = jnp.asarray(np.random.default_rng(0).integers(0, declared.model.vocab_size, (2, 12)), jnp.int32)
    computed = []
    for name, loaded in (('declared', declared), ('alone', alone)):
        loaded.save(tmp_path / name)
        written, read = load_shards(tmp_path / name), Pretrained.load(tmp_path / name, dtype='float32')
        assert set(written) == set(stored)
        for part, tensor in stored.items():
            np.testing.assert_array_equal(np.asarray(written[part]), np.asarray(tensor), err_msg=part)
        logits, again = (np.asarray(each.model.apply(each.variables, ids)) for each in (loaded, read))
        np.testing.assert_array_equal(logits, again)
        computed.append(logits)
    assert np.any(computed[0] != computed[1])



@attending('reference')
def test_a_load_rounds_the_inputs_of_the_expert_projections_its_release_stores_in_fp8_alone(tmp_path):
    """A dynamic-FP8 release whose experts store their gate and up projections in FP8 and their down
    projections as they are (`modules_to_not_convert`): its load rounds the gate and up projections' inputs
    alone (`coded_rows.expert_forms`), so each down projection reads its hidden rows as they are, where a
    model rounding every projection's computes otherwise; it writes a release of the same tensors that loads
    as it computes, and the model rounding every projection's, which its config does not state, is refused
    its release."""
    directory = Path(shutil.copytree(FIXTURES.parent / 'hf/minimax-m2-fp8-tiny', tmp_path / 'source'))
    weights = directory / 'model.safetensors'
    tensors = load_shards(directory)
    downs = [name for name in tensors if re.search(r'\.experts\.\d+\.w2\.weight$', name)]
    assert downs
    for name in downs:
        tensors[name] = codecs.dequantize_fp8_blocks(tensors[name], tensors.pop(f'{name}_scale_inv'))
    save_file(tensors, weights)
    config = json.loads((directory / 'config.json').read_text())
    config['quantization_config']['modules_to_not_convert'].append('w2')
    (directory / 'config.json').write_text(json.dumps(config))
    loaded = Pretrained.load(directory, dtype='float32')
    assert loaded.model.expert_inputs == {'gate_proj': 'fp8_128', 'up_proj': 'fp8_128'}
    every = dataclasses.replace(loaded, model=loaded.model.with_expert_inputs(
        dict.fromkeys(range(loaded.model.num_layers), 'fp8_128')))
    ids = jnp.asarray(np.random.default_rng(0).integers(0, loaded.model.vocab_size, (2, 12)), jnp.int32)
    computed, rounded = (np.asarray(each.model.apply(each.variables, ids)) for each in (loaded, every))
    assert np.any(computed != rounded)
    loaded.save(tmp_path / 'written')
    written, read = load_shards(tmp_path / 'written'), Pretrained.load(tmp_path / 'written', dtype='float32')
    assert set(written) == set(tensors)
    for part, tensor in tensors.items():
        np.testing.assert_array_equal(np.asarray(written[part]), np.asarray(tensor), err_msg=part)
    np.testing.assert_array_equal(np.asarray(read.model.apply(read.variables, ids)), computed)
    with pytest.raises(ExportRefused):
        every.export()



def test_an_expert_layer_rounds_no_projection_it_lacks():
    """An expert layer's input formats name its own projections (`coded_rows.expert_projections`): a `relu2`
    layer's up and down alone, so one naming a gate projection's is refused, as a gated layer naming its gate
    projection's runs."""
    given = jnp.ones((8, 128), jnp.bfloat16), jnp.ones((8, 1), jnp.float32), jnp.zeros((8, 1), jnp.int32)
    forms = {'gate_proj': 'fp8_128', 'up_proj': 'fp8_128'}
    for activation in ('swiglu', 'relu2'):
        layer = ExpertMLP(num_experts=4, hidden_features=256, out_features=128, activation=activation,
                          input_format=forms, dtype=jnp.bfloat16)
        if activation == 'relu2':
            with pytest.raises(ValueError):
                layer.init(jax.random.key(0), *given)
        else:
            layer.init(jax.random.key(0), *given)


def test_a_config_declares_the_rows_of_its_fp8_weights_alone():
    """DeepSeek-V4's scheme is its FP8 Linears', in blocks at powers of two, and none of its fp4 experts',
    whose inputs its config states nothing of. A release of another scheme, or of none, declares no rows
    rounded, and compressed-tensors inputs that share one scale a batch stay refused."""
    config = json.loads((FIXTURES / 'deepseek-v4-flash-0731' / 'config.json').read_text())
    linear, expert = 'layers.3.attn.wq_a.weight', 'layers.3.ffn.experts.0.w1.weight'
    codec = source_quantization(config)
    assert (codec.input_rows(linear), codec.input_rows(expert)) == ('fp8_128_ue8m0', None)
    for scheme in ('static', None):
        stated = {**config['quantization_config'], 'activation_scheme': scheme}
        assert source_quantization({**config, 'quantization_config': stated}).input_rows(linear) is None
    config = json.loads((FIXTURES.parent / 'codecs/storage/fp8/config.json').read_text())
    assert source_quantization(config).input_rows('model.layers.0.mlp.up_proj.weight') is None
    config['quantization_config']['config_groups']['group_0']['input_activations'] = {
        **TOKEN, 'strategy': 'tensor'}
    with pytest.raises(ValueError):
        source_quantization(config)


def test_a_recipe_taking_experts_refuses_a_model_that_rounds_their_inputs():
    """A run's low-precision recipe rounds its experts' inputs itself: a model that rounds them too is
    refused under one that takes its experts, and runs under one that leaves them."""
    layer = ExpertMLP(num_experts=4, hidden_features=256, out_features=128, input_format='nvfp4',
                      dtype=jnp.bfloat16)
    given = jnp.ones((8, 128), jnp.bfloat16), jnp.ones((8, 1), jnp.float32), jnp.zeros((8, 1), jnp.int32)
    variables = layer.init(jax.random.key(0), *given)

    def under(*roles):
        recipe = LowPrecision(recipe='nvfp4', roles=roles)
        with run_precision(Numerics(DTYPE_PRESETS['bf16-mixed'], low_precision=recipe)):
            return layer.apply(variables, *given)

    under('mlp')
    with pytest.raises(RecipeRefused):
        under('experts')


@pytest.mark.parametrize('named', [False, True], ids=['one format', 'each projection named'])
def test_an_expert_layer_launched_over_its_codes_refuses_a_rule_or_a_recipe_over_it(named):
    """On a Blackwell an MXFP8 release's expert layer launches over its rows' codes (`coded_launches`), its
    format stated once or projection by projection alike, and takes neither a quantization's rule over its
    grouped products nor a recipe over its experts, both of which those launches would ignore: each is
    refused before the launches or the products apart are chosen (`expert_rules.ruled`), as each product
    apart refuses them."""
    qwix = pytest.importorskip('qwix')
    experts, width, inner, tokens = 8, 256, 256, 16
    forms = dict.fromkeys(('gate_proj', 'up_proj', 'down_proj'), 'mxfp8') if named else 'mxfp8'
    layer = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, input_format=forms,
                      activation=Situ(GATE_CAP, UP_CAP), dtype=jnp.bfloat16)
    rng = np.random.default_rng(0x642)
    banks = {name: {'kernel': formats.MxFp8Bank.of(jnp.asarray(rng.standard_normal((experts, *shape)),
                                                               jnp.bfloat16))}
             for name, shape in (('gate_proj', (width, inner)), ('up_proj', (width, inner)),
                                 ('down_proj', (inner, width)))}
    given = (jnp.ones((tokens, width), jnp.bfloat16), jnp.full((tokens, 2), 0.5, jnp.float32),
             jnp.asarray(np.stack([rng.permutation(experts)[:2] for _ in range(tokens)]), jnp.int32))

    def traced(model):
        return jax.make_jaxpr(lambda *given: model.apply({QUANTIZATION: banks}, *given))(*given)

    ruled = qwix.quantize_model(layer, qwix.QtProvider([
        qwix.QtRule(module_path='.*', op_names=('ragged_dot',), weight_qtype=jnp.int8)]))
    recipe = Numerics(DTYPE_PRESETS['bf16-mixed'],
                      low_precision=LowPrecision(recipe='nvfp4', roles=('experts',)))
    with generation.assumed('sm103'):
        assert _rows_coded(traced(layer)) == 2
        with pytest.raises(RuleRefused):
            traced(ruled)
        with run_precision(recipe), pytest.raises(RecipeRefused):
            traced(layer)


def test_an_expert_layer_naming_xla_takes_a_rule_over_its_dense_banks_whatever_the_run_names():
    """A Qwix rule over an expert layer's grouped products, its banks dense and its rows rounded to FP8,
    under a run naming Rime's grouped launch: the layer's own `implementation='xla'` names its products first
    (`moe._named`), so the rule's product, XLA's, is taken, as each product apart takes it: the layer computes
    and takes its input's gradient as it does under no name, which the rule's int8 weights set apart from the
    layer's own."""
    qwix = pytest.importorskip('qwix')
    experts, width, inner, tokens = 4, 256, 256, 8
    plain = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, input_format='fp8_128',
                      implementation='xla', dtype=jnp.bfloat16)
    layer = qwix.quantize_model(plain, qwix.QtProvider([
        qwix.QtRule(module_path='.*', op_names=('ragged_dot',), weight_qtype=jnp.int8)]))
    rng = np.random.default_rng(0x667)
    given = (jnp.asarray(rng.standard_normal((tokens, width)), jnp.bfloat16),
             jnp.full((tokens, 2), 0.5, jnp.float32),
             jnp.asarray(np.stack([np.arange(2) + at % 3 for at in range(tokens)]), jnp.int32))
    variables = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width,
                          dtype=jnp.bfloat16).init(jax.random.key(0), *given)

    def pulled(model):
        def both():
            x, *routes = given
            out, pull = jax.vjp(lambda x: model.apply(variables, x, *routes), x)
            return out, *pull(out)
        return [np.asarray(each, np.float32) for each in jax.jit(both)()]

    ruled = pulled(layer)
    with generation.chosen(grouped_matmul='rime'):
        named = pulled(layer)
    unruled = pulled(plain)
    for found, wanted, own in zip(named, ruled, unruled, strict=True):
        np.testing.assert_array_equal(found, wanted)
        assert np.any(found != own)


def _fp8_bank(rng, depth: int, width: int, count: int | None = None):
    """`count` weights `[depth, width]` as an FP8 release stores them, its blocks 128 inputs deep under fp32
    scales of thirty magnitudes, and as its load packs them, stacked where there are several."""
    codec, held = codecs.fp8_blocks(rows='fp8_128'), []
    for _ in range(count or 1):
        weight = rng.standard_normal((width, depth), np.float32) * np.exp2(rng.integers(-15, 16, (width, 1)))
        codes, scales = codecs.quantize_fp8_blocks(weight.astype(np.float32))
        packed = codec.as_packed({'w.weight': codes, 'w.weight_scale_inv': scales}, 'w.weight')
        assert isinstance(packed, codecs.PackedWeight)
        held.append(packed.bank())
        np.testing.assert_array_equal(np.asarray(held[-1].decoded()).T,
                                      codecs.dequantize_fp8_blocks(codes, scales))
    return held[0] if count is None else jax.tree.map(lambda *planes: np.stack(planes), *held)


def _scaled_bank(rng, depth: int, width: int, count: int) -> formats.Fp8Bank:
    """`_fp8_bank`'s `count` matrices, each column's scales over its largest, so no product overflows bf16."""
    bank = _fp8_bank(rng, depth, width, count)
    largest = np.abs(bank.scales).max(axis=-2, keepdims=True)
    return dataclasses.replace(bank, scales=bank.scales / largest / 448)


def _values(bank, dtype) -> jax.Array:
    """An `Fp8Bank`'s weights in at least fp32: each code times its 128-deep block's scale at its column."""
    wide = jnp.promote_types(dtype, jnp.float32)
    by = jnp.repeat(bank.scales.astype(wide), 128, axis=-2)[..., :bank.codes.shape[-1], :]
    return jnp.swapaxes(bank.codes.astype(wide), -1, -2) * by


SIZES = pytest.mark.parametrize('width, inner', [(256, 256), (300, 200)], ids=['whole', 'edges'])
"""Widths of whole blocks of 128, and ones that end within a block."""


@SIZES
@pytest.mark.parametrize('form, devices, axis, rounds', [
    ('fp8_128', 1, 'tensor', 'every'), ('fp8_128', 1, 'tensor', 'gate and up'), *(
        pytest.param(form, 2, axis, rounds, marks=pytest.mark.mesh(devices=2)) for form, axis, rounds in (
            ('fp8_128', 'tensor', 'every'), ('fp8', 'tensor', 'every'), ('fp8_128', 'expert', 'every'),
            ('fp8_128', 'tensor', 'gate and up')))])
def test_an_expert_layer_over_an_fp8_releases_codes_computes_as_vllm(width, inner, form, devices, axis,
                                                                     rounds):
    """An expert layer whose banks are an FP8 release's own codes under its fp32 scales, and its input's and
    routing weights' gradients, on par with vLLM's arithmetic (check 1): each block's fp32 sum of the codes'
    products times its row's scale and its column's, one expert no token chose, an odd count of tokens; its
    banks whole, split over a tensor axis, whose shares end on a block or within one, or within a row of one
    scale, or split by an expert axis under the global dispatch, each device multiplying the rows its own
    experts are routed. A release storing its down projections unconverted (`modules_to_not_convert`) rounds
    its gate and up projections' rows alone, its down projections reading the hidden rows as they are."""
    experts, tokens, chosen = 6, 47, 2
    forms = form if rounds == 'every' else {'gate_proj': form, 'up_proj': form}
    layer = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, input_format=forms,
                      dtype=jnp.bfloat16, dispatch='global' if axis == 'expert' else 'auto')
    choice = np.random.default_rng(5)
    indices = jnp.asarray(np.stack([choice.permutation(experts - 1)[:chosen] for _ in range(tokens)]),
                          jnp.int32)
    routed = jnp.asarray(choice.dirichlet(np.ones(chosen), tokens), jnp.float32)
    names = {'gate_proj': (width, inner), 'up_proj': (width, inner), 'down_proj': (inner, width)}

    def draw(seed):
        rng = np.random.default_rng([0xF8C0, seed])
        rows, moved = (jnp.asarray(rng.standard_normal((tokens, width)), jnp.bfloat16) for _ in range(2))
        # Each bank's columns of one size, so no product overflows bf16.
        banks = {name: _scaled_bank(rng, *sizes, experts) for name, sizes in names.items()}
        if rounds != 'every':
            # The down projections stored as their values, which the load holds as they are.
            banks['down_proj'] = _values(banks['down_proj'], jnp.bfloat16).astype(jnp.bfloat16)
        return rows, routed, banks, moved

    def pulled(run):
        def both(x, routed, banks, moved):
            out, pull = jax.vjp(lambda x, routed: run(banks, x, routed), x, routed)
            return out, *pull(moved)
        return both

    def dew(banks, x, routed):
        packed = {name: {'kernel': bank} for name, bank in banks.items() if isinstance(bank, formats.Fp8Bank)}
        dense = {name: {'kernel': bank} for name, bank in banks.items() if name not in packed}
        return layer.apply({QUANTIZATION: packed, **({'params': dense} if dense else {})}, x, routed, indices)

    def stated(banks, x, routed):
        values = (bank if not isinstance(bank, formats.Fp8Bank) else _values(bank, x.dtype)
                  for bank in (banks[name] for name in names))
        return _experts(form, x, routed, indices, *values, down_rounded=rounds == 'every')

    mesh = MeshSpec(**{axis: devices}).build(jax.devices()[:devices])
    with jax.set_mesh(mesh) if devices > 1 else contextlib.nullcontext(), nn.logical_axis_rules(
            DEFAULT_RULES):
        run = jax.jit(pulled(dew))
        assert_as_exact(run, jax.jit(pulled(stated)), draw,
                        f'{form} rows, {rounds} rounded, banks of {width} and {inner}, {devices} devices '
                        f'on {axis}', seeds=16)


def _expert_banks(banks: dict) -> dict:
    """An expert layer's banks under the collection its call reads a release's codes from."""
    return {QUANTIZATION: {name: {'kernel': bank} for name, bank in banks.items()}}


def _split_down_mesh():
    """Two devices of an Explicit expert axis, and each leaf of an FP8 release's bank placed on them: a down
    bank's split by its experts (past a scanned stack's layers), any other held whole."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    mesh = jax.make_mesh((2,), ('expert',), devices=jax.devices()[:2], axis_types=(AxisType.Explicit,))

    def placed(name: str, bank, stacked: bool = False):
        spec = P(*(None,) * stacked, 'expert') if name == 'down_proj' else P()
        return jax.tree.map(lambda plane: jax.device_put(jnp.asarray(plane), NamedSharding(mesh, spec)), bank)

    return mesh, placed


@pytest.mark.mesh(devices=2)
def test_a_scanned_expert_layer_over_fp8_codes_held_whole_beside_split_ones_computes_as_one_device_does():
    """A scanned run's expert layer over an FP8 release's stacked codes (`BANKED_EXPERTS`, each bank read at
    its layer in place, `Layered`) on an Explicit expert axis, its gate and up stacks held whole on both
    devices and its down stack split by its experts: each device's read slices the whole stacks to its own
    experts and keeps the split one in place, and the launches read every bank whole (`at_layer`), where they
    read one stack's layer of banks a slice had left whole (row 21751); the layer computes as one device
    does, to the exchange's rounding of each device's sums for their trip."""
    from dew.nn.expert_parameters import BANKED_EXPERTS, at_iteration

    experts, width, inner, tokens, layers = 4, 256, 256, 15, 2
    rng = np.random.default_rng(21751)
    layer = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, input_format='fp8_128',
                      dtype=jnp.bfloat16)
    indices = jnp.asarray(np.stack([rng.permutation(experts)[:2] for _ in range(tokens)]), jnp.int32)
    routed = jnp.asarray(rng.dirichlet(np.ones(2), tokens), jnp.float32)
    x = jnp.asarray(rng.standard_normal((tokens, width)), jnp.bfloat16)
    names = {'gate_proj': (width, inner), 'up_proj': (width, inner), 'down_proj': (inner, width)}
    banks = {name: jax.tree.map(lambda plane: plane.reshape(layers, experts, *plane.shape[1:]),
                                _scaled_bank(rng, *sizes, layers * experts)) for name, sizes in names.items()}

    def held(banks) -> dict:
        return at_iteration({BANKED_EXPERTS: {name: {'kernel': bank} for name, bank in banks.items()}},
                            jnp.int32(1))

    run = jax.jit(lambda variables, x: layer.apply(variables, x, routed, indices))
    whole = run(held(banks), x)
    mesh, placed = _split_down_mesh()
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        split = run(held({name: placed(name, bank, stacked=True) for name, bank in banks.items()}),
                    placed('tokens', x))
    assert_rows_near(np.asarray(split, np.float32), np.asarray(whole, np.float32), 'tokens', scaled=2.0**-6)


@pytest.mark.mesh(devices=2)
def test_an_fp8_banks_scales_a_dispatch_gathers_keep_their_float32_bits():
    """A global dispatch's expert layer over an FP8 release's codes, its tokens and each bank's depth split
    over an Explicit fsdp axis, a route a token: each device gathers every bank whole, each plane in its own
    dtype, the codes' fp32 scales unrounded, where it gathered them as a bank's in the layer's bfloat16 (row
    21752), and the layer computes what one device does. Each scale lies just below a bfloat16 midpoint
    (`1 + 2**-8 - 2**-16` times a power of two), which bfloat16 rounds by nearly 2**-8, two of the output's
    steps through the gate and the up products."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    experts, width, inner, tokens = 4, 256, 256, 16
    rng = np.random.default_rng(21752)
    layer = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, input_format='fp8_128',
                      dtype=jnp.bfloat16, dispatch='global')
    indices = jnp.asarray(rng.integers(0, experts, (tokens, 1)), jnp.int32)
    routed = jnp.ones((tokens, 1), jnp.float32)
    x = jnp.asarray(rng.standard_normal((tokens, width)), jnp.bfloat16)

    def midway(bank: formats.Fp8Bank) -> formats.Fp8Bank:
        powers = np.exp2(np.round(np.log2(np.asarray(bank.scales))))
        return dataclasses.replace(bank, scales=(powers * (1 + 2.0**-8 - 2.0**-16)).astype(np.float32))

    names = {'gate_proj': (width, inner), 'up_proj': (width, inner), 'down_proj': (inner, width)}
    banks = {name: midway(_scaled_bank(rng, *sizes, experts)) for name, sizes in names.items()}
    run = jax.jit(lambda banks, x, routed, indices: layer.apply(_expert_banks(banks), x, routed, indices))
    whole = np.asarray(run(banks, x, routed, indices), np.float64)
    mesh = jax.make_mesh((2,), ('fsdp',), devices=jax.devices()[:2], axis_types=(AxisType.Explicit,))

    def put(value, *spec):
        return jax.device_put(jnp.asarray(value), NamedSharding(mesh, P(*spec)))

    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        held = {name: formats.Fp8Bank(put(bank.codes, None, None, 'fsdp'), put(bank.scales, None, 'fsdp'))
                for name, bank in banks.items()}
        split = np.asarray(run(held, put(x, 'fsdp'), put(routed, 'fsdp'), put(indices, 'fsdp')), np.float64)
    largest = np.max(np.abs(whole))
    assert largest > 0
    assert_rows_near(split / largest, whole / largest, 'tokens', scaled=2.0**-12)


@pytest.mark.mesh(devices=2)
def test_an_fp8_bank_whose_scales_describe_one_expert_beside_split_codes_is_refused():
    """An FP8 release's bank of two experts whose scales, held whole on both devices of an Explicit expert
    axis, are one expert's `[1, steps, width]` beside codes the axis splits: its dispatch admits the bank
    whole before either device reads its share (`expert_parameters.admitted_banks`), where each device's
    read of the scales at its own expert, clamped to the one, passed as its share's (row 21755)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    rng = np.random.default_rng(21755)
    layer = ExpertMLP(num_experts=2, hidden_features=256, out_features=256, input_format='fp8_128',
                      dtype=jnp.bfloat16)
    banks = {name: _scaled_bank(rng, 256, 256, 2) for name in ('gate_proj', 'up_proj', 'down_proj')}
    x = jnp.asarray(rng.standard_normal((7, 256)), jnp.bfloat16)
    indices, routed = jnp.zeros((7, 1), jnp.int32), jnp.ones((7, 1), jnp.float32)
    run = jax.jit(lambda banks, x: layer.apply(_expert_banks(banks), x, routed, indices))
    mesh = jax.make_mesh((2,), ('expert',), devices=jax.devices()[:2], axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        placed = {name: formats.Fp8Bank(
            jax.device_put(jnp.asarray(bank.codes), NamedSharding(mesh, P('expert'))),
            jax.device_put(jnp.asarray(bank.scales[:1]), NamedSharding(mesh, P())))
            for name, bank in banks.items()}
        with pytest.raises(ValueError):
            run(placed, jax.device_put(x, NamedSharding(mesh, P())))


@SIZES
@pytest.mark.parametrize('rows, axes, fsdp', [(1, None, 0), (7, None, 0), *(
    pytest.param(4, axes, fsdp, marks=pytest.mark.mesh(devices=4)) for axes, fsdp in (
        (('embed', 'mlp'), 1), (('mlp', 'embed'), 1), (('embed', 'mlp'), 2)))],
    ids=['one', 'seven', 'columns', 'inputs', 'both'])
def test_a_linear_over_an_fp8_releases_codes_computes_as_vllm(width, inner, rows, axes, fsdp):
    """A biased bf16 Linear over an FP8 release's own codes, a decode's odd count of rows, and its input's
    gradient, on par with each block's fp32 sum of the codes' products times its row's scale and its
    column's, rounded before the bias (check 1); its rows over two devices, its matrix over two more by its
    columns or its inputs, or over all four by both. A layer whose product keeps fp32 sums keeps these."""
    record = InputQuantization(sites=(('plain', 'fp8_rows'),), rows='fp8_128')

    class Plain(nn.Module):
        product: Callable | None = None

        @nn.compact
        def __call__(self, x):
            return Dense(inner, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, dot_general=self.product,
                         kernel_axes=axes, name='plain')(x)

    model = record.apply(Plain())

    def draw(seed):
        rng = np.random.default_rng([0xF8C1, seed])
        x, moved, bias = (jnp.asarray(rng.standard_normal(shape), jnp.bfloat16)
                          for shape in ((rows, 1, width), (rows, 1, inner), (inner,)))
        return x, _fp8_bank(rng, width, inner), bias, moved

    def dew(x, bank, bias, moved):
        marks = record.declared()['plain']
        variables = {'params': {'plain': {'bias': bias}}, QUANTIZATION: {'plain': {**marks, 'kernel': bank}}}
        out, pull = jax.vjp(functools.partial(model.apply, variables), x)
        return out, *pull(moved)

    def stated(x, bank, bias, moved):
        kernel = _values(bank, x.dtype)
        out, pull = jax.vjp(lambda x: _fp8_product(x, kernel, 'fp8_128').astype(x.dtype) + bias, x)
        return out, *pull(moved)

    mesh = MeshSpec(fsdp=fsdp, tensor=2).build(jax.devices()[:4]) if fsdp else None
    with jax.set_mesh(mesh) if mesh else contextlib.nullcontext(), nn.logical_axis_rules(DEFAULT_RULES):
        assert_as_exact(jax.jit(dew), jax.jit(stated), draw,
                        f'an FP8 Linear of {width} and {inner}, {rows} rows, {axes}, fsdp {fsdp}', seeds=16)
        if mesh and fsdp == 2 and width == 256:
            # The axis splitting the rows and the matrix's inputs leaves each device the rows it held.
            assert 'fsdp' in mesh_axes(jax.jit(dew)(*draw(0))[0].sharding.spec[0])
    x, bank, _, _ = draw(0)
    held = {'params': {'plain': {'bias': jnp.zeros((inner,), jnp.bfloat16)}},
            QUANTIZATION: {'plain': {**record.declared()['plain'], 'kernel': bank}}}
    whole = jnp.asarray(record.apply(Plain(fp32_result_dot_general())).apply(held, x))
    assert whole.dtype == jnp.float32 and np.any(whole != whole.astype(jnp.bfloat16))


@pytest.mark.parametrize('precision', [None, jax.lax.DotAlgorithmPreset.F32_F32_F32],
                         ids=['its-codes', 'a-declared-algorithm'])
def test_an_fp8_banks_product_holds_every_order(precision):
    """The product of FP8 rows and an FP8 bank is the rows' values' product with the bank's values and moves
    as it does, forward, back and at a second order, through a gather and from a bank's middle matrix on, one
    group empty: its rows' rounding passed straight through, the bank frozen. Declaring a dot algorithm,
    which the codes' product is not, the products take it, and its selector's launches refuse it (row
    21582)."""
    rng = np.random.default_rng(0xF8C2)
    bank, sizes = _fp8_bank(rng, 300, 200, 6), jnp.asarray([5, 0, 8], jnp.int32)
    bank = dataclasses.replace(bank, scales=np.full_like(bank.scales, 1 / 448))
    x, moved = (jnp.asarray(rng.standard_normal((9, 300)), jnp.float32) for _ in range(2))
    table = jnp.asarray(rng.integers(0, 9, 13), jnp.int32)
    held = np.asarray(_values(bank, jnp.float32))[3 + np.repeat(np.arange(3), np.asarray(sizes))]

    def product(x):
        return fp8_bank_product(x, fp8_row_codes(x, 'fp8_128'), bank, sizes, table=table, first=jnp.int32(3),
                                precision=precision)

    def turned(rows):
        return np.einsum('rd,rdw->rw', np.asarray(rows)[np.asarray(table)], held)

    def back(cotangent):
        each = np.einsum('rw,rdw->rd', cotangent, held)
        return np.stack([each[np.asarray(table) == at].sum(0) for at in range(len(x))])

    coded = fp8_row_codes(x, 'fp8_128')
    rows = np.asarray(coded.codes, np.float64) * np.repeat(np.asarray(coded.scales, np.float64).T, 128, -1)
    assert_rows_near(np.asarray(product(x)), turned(rows[:, :300]), 'an FP8 bank', scaled=1e-5)
    stated = [each for each in equations(jax.make_jaxpr(product)(x)) if 'precision' in each.params
              and precision in jax.tree.leaves(each.params['precision'])]
    assert bool(stated) == (precision is not None), stated
    if precision is not None:
        # Its selector's launches refuse the declaration: left to it, XLA's product; named, a refusal.
        with generation.assumed('sm90'), generation.routes() as routes:
            jax.eval_shape(product, x)
        assert {(route.kernel, route.refusal and route.refusal.code) for route in routes
                if route.choice == 'blockwise_fp8'} == {('xla', 'precision')}, routes
        with (generation.assumed('sm90'), generation.chosen(blockwise_fp8='rime'),
              pytest.raises(KernelRefused) as refused):
            jax.eval_shape(product, x)
        assert (refused.value.choice, refused.value.kernel, refused.value.first.code) == (
            'blockwise_fp8', 'rime', 'precision')
    _, passed = jax.jvp(product, (x,), (moved,))
    assert_rows_near(np.asarray(passed), turned(moved), 'an FP8 bank, tangent', scaled=1e-5)
    out, pull = jax.vjp(product, x)
    assert_rows_near(np.asarray(pull(out)[0]), back(np.asarray(out)), 'an FP8 bank, gradient', scaled=1e-5)
    _, twice = jax.jvp(jax.grad(lambda x: jnp.sum(product(x) ** 2)), (x,), (moved,))
    assert_rows_near(np.asarray(twice), 2 * back(turned(moved)), 'an FP8 bank, second order', scaled=1e-5)


def test_an_fp8_banks_product_declaring_half_sums_multiplies_its_values():
    """A product declaring half-precision sums (F16_F16_F16) multiplies the rows' values by the bank's under
    them: codes of 448 under scales of 1/448 each, whose products of codes alone (448², past FP16's largest)
    a half sum would overflow, multiply as their values, ones, forward and for the rows' gradient (row
    21582)."""
    depth, width, tokens = 256, 128, 4
    bank = formats.Fp8Bank(jnp.full((1, width, depth), 448, jnp.float8_e4m3fn),
                           jnp.full((1, depth // 128, width), 1 / 448, jnp.float32))
    x = jnp.ones((tokens, depth), jnp.float32)

    def product(x):
        return fp8_bank_product(x, fp8_row_codes(x, 'fp8_128'), bank, jnp.asarray([tokens], jnp.int32),
                                precision=jax.lax.DotAlgorithmPreset.F16_F16_F16)

    out, pull = jax.vjp(product, x)
    np.testing.assert_array_equal(np.asarray(out), np.full((tokens, width), depth, np.float32))
    np.testing.assert_array_equal(np.asarray(pull(jnp.ones_like(out))[0]), np.full((tokens, depth), width))


def test_an_fp8_banks_product_holds_its_codes_across_its_derivative():
    """The product of FP8 rows and an FP8 release's bank, at its codes' arithmetic and declaring another
    (F32_F32_F32), decodes the bank's values for its derivative inside it, again where its transpose runs:
    what the derivative saves is the codes, a byte a value, never the values, which a scanned run training
    adapters over the release stacked for every layer in fp32 (rows 14220, 21626)."""
    rng = np.random.default_rng(0xF8C5)
    depth, width = 256, 128
    bank, sizes = _fp8_bank(rng, depth, width, 2), jnp.asarray([5, 3], jnp.int32)
    x = jnp.asarray(rng.standard_normal((8, depth)), jnp.float32)
    for precision in (None, jax.lax.DotAlgorithmPreset.F32_F32_F32):
        def product(x, precision=precision):
            return fp8_bank_product(x, fp8_row_codes(x, 'fp8_128'), bank, sizes, precision=precision)

        held = [aval for aval in saved_past_arguments(product, x)
                if aval.size >= depth * width and jnp.dtype(aval.dtype).itemsize > 1]
        assert not held, (precision, held)


@pytest.mark.parametrize('grouped', [False, True], ids=['dense', 'grouped'])
def test_gemm_over_an_fp8_bank_declaring_fp32_products_multiplies_its_fp32_values(grouped):
    """`gemm.gemm` of rows left as they are over an FP8 release's bank, declaring fp32 products
    (F32_F32_F32): a unit row against a code of one under a block scale of 0.1 is fp32's 0.1, forward and in
    the rows' gradient, where the bank's bf16 values, which a product declaring none multiplies, hold bf16's
    (row 21623); a call naming bf16 operands (`compute`) rounds both, its rows of 1 + 2^-9 ones."""
    depth, width = 128, 8
    codes = np.zeros((width, depth), ml_dtypes.float8_e4m3fn)
    codes[0, 0] = 1
    bank = formats.Fp8Bank(codes, np.full((1, width), 0.1, np.float32))
    sizes = None
    if grouped:
        bank = jax.tree.map(lambda plane: np.stack([plane, plane]), bank)
        sizes = jnp.asarray([1, 1], jnp.int32)
    picked = jnp.zeros((2, width), jnp.float32).at[:, 0].set(1.0)
    fp32, narrowed = jax.lax.DotAlgorithmPreset.F32_F32_F32, np.float32(ml_dtypes.bfloat16(0.1))
    for precision, compute, row, value in ((None, None, 1.0, narrowed), (fp32, None, 1.0, np.float32(0.1)),
                                           (fp32, jnp.bfloat16, 1 + 2.0**-9, narrowed)):
        def product(x, precision=precision, compute=compute):
            return gemm.gemm(x, bank, sizes, out_dtype=jnp.float32, precision=precision, compute=compute)

        out, pull = jax.vjp(product, jnp.zeros((2, depth), jnp.float32).at[:, 0].set(row))
        np.testing.assert_array_equal(np.asarray(out)[:, 0], value)
        np.testing.assert_array_equal(np.asarray(pull(picked)[0])[:, 0], value)


@pytest.mark.parametrize('declared', [False, True], ids=['default', 'declared'])
def test_gemm_over_an_fp8_bank_reads_its_transpose_as_of_its_values(declared):
    """`gemm.gemm(..., transpose_rhs=True)` over an FP8 release's bank `[depth, width]`, wider than deep,
    multiplies rows of its width by its values' transpose, at its codes' arithmetic and declaring fp32
    products alike: the call's transposition is of the bank's logical layout, whichever way its codes lie."""
    depth, width = 128, 256
    rng = np.random.default_rng(21626)
    codes = rng.integers(-4, 5, (width, depth)).astype(ml_dtypes.float8_e4m3fn)
    bank = formats.Fp8Bank(codes, np.full((1, width), 0.5, np.float32))
    rows = jnp.asarray(rng.integers(-3, 4, (4, width)), jnp.bfloat16)
    precision = jax.lax.DotAlgorithmPreset.F32_F32_F32 if declared else None
    out = gemm.gemm(rows, bank, None, transpose_rhs=True, out_dtype=jnp.float32, precision=precision)
    # Small integers under a power-of-two scale: every value, product and sum exact.
    values = np.asarray(codes, np.float32).T * 0.5
    np.testing.assert_array_equal(np.asarray(out), np.asarray(rows, np.float32) @ values.T)


@pytest.mark.parametrize('refused', ['several outputs', 'transposed'])
def test_a_declared_fp8_banks_formed_rows_keep_the_compute_its_call_names(refused):
    """`gemm.gemm` over an FP8 release's bank declaring fp32 products (F32_F32_F32), its rows fp32 and its
    `compute` bf16, its prologue's formed operand (`applied`) in bf16 beside a part no packed product takes
    (several outputs, a transposed matrix): the call over the bank's fp32 values, its formed operand kept in
    the dtype the call names, forward and in the rows' gradient through the prologue (row 21626)."""
    from dew.nn.kernels.hooks import Hook

    depth, width = 128, 256
    transposed = refused == 'transposed'
    rng = np.random.default_rng(21626)
    codes = rng.integers(-4, 5, (width, depth)).astype(ml_dtypes.float8_e4m3fn)
    bank = formats.Fp8Bank(codes, np.full((1, width), 0.1, np.float32))
    rows = jnp.asarray(rng.standard_normal((8, width if transposed else depth)), jnp.float32)
    cotangent = jnp.asarray(rng.standard_normal((8, depth if transposed else width)), jnp.float32)
    options = {'transpose_rhs': True} if transposed else {'out_dtypes': (jnp.bfloat16,)}

    def doubled(x):
        return x * 2

    def loss(rows, matrix):
        formed = jax.lax.stop_gradient(doubled(rows.astype(jnp.bfloat16)))
        out = gemm.gemm(rows, matrix, None, prologue=Hook(doubled), applied=formed, compute=jnp.bfloat16,
                        out_dtype=jnp.bfloat16, precision=jax.lax.DotAlgorithmPreset.F32_F32_F32, **options)
        return jnp.vdot(jnp.asarray(out[0] if isinstance(out, tuple) else out, jnp.float32), cotangent)

    found = jax.value_and_grad(loss)(rows, bank)
    wanted = jax.value_and_grad(loss)(rows, bank.decoded(jnp.float32))
    assert np.any(np.asarray(found[1]))
    for got, want in zip(found, wanted, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize('experts', [False, True], ids=['linear', 'experts'])
def test_a_declared_half_sum_over_a_split_fp8_depth_is_one_accumulation(experts):
    """A product over an FP8 release's codes declaring half sums (F16_F16_F16), its depth split over two
    devices: one half sum over the whole contraction, as one device's, where each device's half sum added in
    fp32 kept a term past a half's last bit: rows of 1 and 2^-12 on two 128-deep blocks sum to 1 (row
    21624)."""
    half = jax.lax.DotAlgorithmPreset.F16_F16_F16
    bank = formats.Fp8Bank(jnp.ones((1, 128, 256), jnp.float8_e4m3fn), jnp.ones((1, 2, 128), jnp.float32))
    x = jnp.zeros((4, 256), jnp.float32).at[:, 0].set(1.0).at[:, 128].set(2.0**-12)

    def product(x):
        if experts:
            return fp8_experts_product(RoundedRows(x, 'fp8_128', x.dtype), None, bank,
                                       EXPERT_AXES['down_proj'], jnp.asarray([4], jnp.int32), precision=half)
        return fp8_linear_product(x, 'fp8_128', jax.tree.map(lambda plane: plane[0], bank), ('mlp', 'embed'),
                                  out_dtype=x.dtype, precision=half)

    # As an accelerator sums fp32 products under a stated algorithm, where a test CPU's wide arithmetic sums
    # them in float64 whatever it states (`dew.nn.precision.FP32_SUMS`).
    with jax.default_matmul_precision(FP32_SUMS):
        one = jax.jit(product)(x)
        with jax.set_mesh(MeshSpec(tensor=2).build(jax.devices()[:2])), nn.logical_axis_rules(DEFAULT_RULES):
            split = jax.jit(product)(x)
    for found in (one, split):
        np.testing.assert_array_equal(np.asarray(found)[:, 0], 1.0)


def test_a_packed_fp8_linear_multiplies_at_its_sum_policys_precision():
    """A Linear over an FP8 release's own codes whose product's policy states its precision
    (`fp32_result_dot_general(F16_F16_F16)`, the layer stating none) multiplies under it: half sums, rows of 1
    and 2^-12 on two 128-deep blocks summing to 1, where the policy stating none sums 1 + 2^-12 (row
    21634)."""
    bank = formats.Fp8Bank(np.ones((128, 256), ml_dtypes.float8_e4m3fn), np.ones((2, 128), np.float32))
    x = jnp.zeros((4, 256), jnp.float32).at[:, 0].set(1.0).at[:, 128].set(2.0**-12)

    def out(policy):
        layer = Dense(128, use_bias=False, dtype=jnp.float32, dot_general=policy)
        with INPUT_ROWS('fp8_128'), jax.default_matmul_precision(FP32_SUMS):
            return np.asarray(layer.apply({QUANTIZATION: {'kernel': bank}}, x), np.float32)[:, 0]

    np.testing.assert_array_equal(out(fp32_result_dot_general(jax.lax.DotAlgorithmPreset.F16_F16_F16)), 1.0)
    np.testing.assert_array_equal(out(fp32_result_dot_general()), np.float32(1 + 2.0**-12))


@pytest.mark.parametrize('owner', ['rule', 'recipe'])
def test_a_packed_fp8_linear_of_its_own_sums_refuses_another_quantizer(owner):
    """A Linear over an FP8 release's own codes whose product states sums of its own (`SumsWide`, its codes
    then decoded for that product) is still the codes' to multiply: a Qwix rule or a run's recipe over it is
    refused, as over the launch of its codes, never a second quantization of them (row 21635)."""
    bank = _fp8_bank(np.random.default_rng(0xC03), 256, 256)
    layer = Dense(256, use_bias=False, dtype=jnp.bfloat16, dot_general=_Summed(fp32_result_dot_general()))
    x = jnp.ones((8, 256), jnp.bfloat16)

    def run(model, scope=None):
        with scope or contextlib.nullcontext(), INPUT_ROWS('fp8_128'):
            return model.apply({QUANTIZATION: {'kernel': bank}}, x)

    assert jnp.asarray(run(layer)).dtype == jnp.float32
    if owner == 'rule':
        qwix = pytest.importorskip('qwix')
        provider = qwix.QtProvider([qwix.QtRule(module_path='.*', weight_qtype=jnp.int8)])
        with pytest.raises(RuleRefused):
            run(qwix.quantize_model(layer, provider))
        return
    recipe = LowPrecision(recipe='nvfp4', roles=('mixer',))
    with pytest.raises(RecipeRefused), projection_role('mixer'):
        run(layer, run_precision(Numerics(DTYPE_PRESETS['bf16-mixed'], low_precision=recipe)))


@pytest.mark.parametrize('devices, axis', [(1, 'tensor'), *(
    pytest.param(2, axis, marks=pytest.mark.mesh(devices=2)) for axis in ('tensor', 'expert'))])
@pytest.mark.parametrize('target', ['sm90', 'sm103'])
@pytest.mark.parametrize('rule', [None, 'another', '.*'], ids=['unquantized', 'another ruled', 'ruled'])
def test_a_gpu_multiplies_an_fp8_releases_codes_by_its_step_scaled_launch(target, devices, axis, rule):
    """On a Hopper and on a Blackwell every product of an expert layer over an FP8 release's codes is Rime's
    launch over the codes and their fp32 scales, each device's over its share where a tensor axis splits
    the banks, or over its own experts where an expert axis splits them and the global dispatch multiplies
    rows no batch axis divides where they lie, and none is decoded for XLA's, its gradient taken too: alike
    in a model Qwix quantizes by a rule over another layer, whose products' interception passes them by. A
    rule over the layer's own grouped products, whose quantized kernel a launch over codes would ignore, is
    refused."""
    experts, width, inner, shape = 8, 1024, 2048, jax.ShapeDtypeStruct
    tokens = 15 if axis == 'expert' else 16
    layer = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, input_format='fp8_128',
                      dtype=jnp.bfloat16, dispatch='global' if axis == 'expert' else 'auto')

    def bank(depth, out):
        return {'kernel': formats.Fp8Bank(shape((experts, out, depth), jnp.float8_e4m3fn),
                                          shape((experts, depth // 128, out), jnp.float32))}

    if rule is not None:
        qwix = pytest.importorskip('qwix')
        layer = qwix.quantize_model(layer, qwix.QtProvider([
            qwix.QtRule(module_path=rule, op_names=('ragged_dot',), weight_qtype=jnp.int8)]))

    def run(banks, x, weights, ids):
        def call(x):
            return jnp.asarray(layer.apply({QUANTIZATION: banks}, x, weights, ids))

        with inference_exchanges():
            out = call(x)
        return out, jax.vjp(call, x)[1](out)

    banks = {'gate_proj': bank(width, inner), 'up_proj': bank(width, inner), 'down_proj': bank(inner, width)}
    mesh = generation.gpu_mesh(MeshSpec(**{axis: devices}).build(jax.devices()[:devices]), target)
    refused = pytest.raises(RuleRefused) if rule == '.*' else contextlib.nullcontext()
    with (refused, generation.assumed(target), jax.sharding.use_abstract_mesh(mesh) if devices > 1 else
          contextlib.nullcontext(), nn.logical_axis_rules(DEFAULT_RULES), generation.routes() as routes):
        jax.jit(run).trace(banks, shape((tokens, width), jnp.bfloat16), shape((tokens, 2), jnp.float32),
                           shape((tokens, 2), jnp.int32)).lower(lowering_platforms=('cuda',))
    taken = [route for route in routes if route.choice is generation.Choice.BLOCKWISE_FP8]
    if rule == '.*':
        assert not taken, taken
    else:
        assert len(taken) >= 3 and {route.kernel for route in taken} == {'rime'}, taken


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize('axes, depth', [
    (('embed', 'mlp'), 384), (('mlp', 'embed'), 512), (('mlp', 'embed'), 384), (('mlp', 'embed'), 896)],
    ids=['columns', 'inputs', 'cut', 'cut-deep'])
def test_a_split_fp8_linear_launches_on_each_devices_share(axes, depth):
    """A tensor axis splits a packed Linear's matrix by its columns or by its inputs, into whole blocks or
    across one: each device launches over its share, as a run that names Rime's launch asks."""
    shape = jax.ShapeDtypeStruct
    bank = formats.Fp8Bank(shape((256, depth), jnp.float8_e4m3fn), shape((depth // 128, 256), jnp.float32))
    x = shape((8, depth), jnp.bfloat16)

    def product(x, bank):
        return fp8_linear_product(x, 'fp8_128', bank, axes, out_dtype=x.dtype)

    mesh = generation.gpu_mesh(MeshSpec(tensor=2).build(jax.devices()[:2]), 'sm90')
    with (generation.assumed('sm90'), jax.sharding.use_abstract_mesh(mesh),
          nn.logical_axis_rules(DEFAULT_RULES), generation.routes() as routes):
        jax.make_jaxpr(product)(x, bank)
        with generation.chosen(blockwise_fp8='rime'):
            jax.make_jaxpr(product)(x, bank)
    taken = [route for route in routes if route.choice is generation.Choice.BLOCKWISE_FP8]
    assert len(taken) == 2 and {route.kernel for route in taken} == {'rime'}, taken


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize('form', ['fp8_128', 'fp8'])
@pytest.mark.parametrize('owner', ['linear', 'experts'])
def test_a_block_two_devices_hold_rounds_at_the_scale_its_largest_sets(owner, form):
    """Inputs split at 192 of 384, inside their second block, whose largest lies past the split under a zero
    weight: what the rest of the block rounds to tells its scale. A Linear whose rows the splitting axis holds
    too, and a scanned stack's layer of experts over routed rows, each forward and back, compute what one
    device does; so does the matrix its placement laid for the two shares once (`Fp8Bank.laid_over`, row
    21502), exactly what each call laying its share computes."""
    rng, depth, width = np.random.default_rng(0xC07), 384, 256
    layers, experts = (2, 4) if owner == 'experts' else (1, 1)
    bank = _fp8_bank(rng, depth, width, layers * experts)
    bank = dataclasses.replace(bank, codes=np.where(np.arange(depth) == 200, 0, bank.codes))
    x = jnp.asarray(rng.standard_normal((8, depth)) / 128, jnp.float32).at[:, 200].set(100)
    routes = jnp.asarray(rng.integers(0, 8, 12), jnp.int32)
    moved = jnp.asarray(rng.standard_normal((8 if owner == 'linear' else 12, width)), jnp.float32)

    def product(x, bank=bank):
        if owner == 'linear':
            matrix = jax.tree.map(lambda plane: plane[0], bank)
            return fp8_linear_product(x, form, matrix, ('embed', 'mlp'), out_dtype=x.dtype)
        kernel = Layered(jax.tree.map(
            lambda plane: jnp.asarray(plane.reshape(layers, experts, *plane.shape[1:])), bank), jnp.int32(1))
        return fp8_experts_product(RoundedRows(x, form, x.dtype), Gathered(x, routes, None), kernel,
                                   EXPERT_AXES['down_proj'], jnp.asarray([5, 0, 4, 3], jnp.int32))

    def both(x, bank=bank):
        out, pull = jax.vjp(functools.partial(product, bank=bank), x)
        return out, pull(moved)[0]

    one = jax.jit(both)(x)
    assert np.any(one[0] != jax.jit(product)(x.at[:, 200].set(0)))
    spec = MeshSpec(fsdp=2, tensor=2) if owner == 'linear' else MeshSpec(tensor=2)
    count = 4 if owner == 'linear' else 2
    with jax.set_mesh(spec.build(jax.devices()[:count])), nn.logical_axis_rules(DEFAULT_RULES):
        split = jax.jit(both)(x)
        laid = jax.jit(functools.partial(both, bank=bank.laid_over(2)))(x)
    for name, whole, shared, once in zip(('value', 'gradient'), one, split, laid, strict=True):
        assert_rows_near(np.asarray(shared), np.asarray(whole), f'{owner}, {form} rows, {name}', scaled=1e-6)
        np.testing.assert_array_equal(np.asarray(once), np.asarray(shared))


@pytest.mark.parametrize('depth, shares', [(384, 2), (768, 4), (896, 2), (640, 5), (512, 2)])
def test_an_fp8_releases_matrix_laid_for_its_shares_reads_as_it_lies_whole(depth, shares):
    """An FP8 release's matrix laid for devices splitting its depth inside its 128-deep steps
    (`Fp8Bank.laid_over`: Qwen3-30B-A3B's experts' 768 inputs over four, 192 each) lies as each device's
    launch reads its share, the steps it spans laid where it lies in them, and reads as it lies whole: its
    shape, its decoded values, its record (`formats.stored`) and its planes unlaid (`unlaid`); one whose
    shares are whole steps, itself."""
    bank = _fp8_bank(np.random.default_rng(depth + shares), depth, 256, 3)
    laid = bank.laid_over(shares)
    share = depth // shares
    assert (laid is bank) == (share % 128 == 0)
    if laid is bank:
        return
    steps = formats.fp8_share_steps(share)
    assert laid.laid == (shares, depth) and laid.shape == bank.shape
    assert (laid.codes.shape, laid.scales.shape) == ((3, 256, shares * steps * 128), (3, shares * steps, 256))
    for at in range(shares):
        first, offset = divmod(at * share, 128)
        lane = laid.codes[..., at * steps * 128:(at + 1) * steps * 128]
        np.testing.assert_array_equal(lane[..., offset:offset + share],
                                      bank.codes[..., at * share:(at + 1) * share])
        assert not np.any(np.asarray(lane[..., :offset], np.float32))
        assert not np.any(np.asarray(lane[..., offset + share:], np.float32))
        held = bank.scales[:, first:first + steps]
        np.testing.assert_array_equal(laid.scales[:, at * steps:at * steps + len(held[0])], held)
    jax.tree.map(np.testing.assert_array_equal, laid.unlaid(), bank)
    np.testing.assert_array_equal(np.asarray(laid.decoded()), np.asarray(bank.decoded()))
    jax.tree.map(np.testing.assert_array_equal, formats.stored(laid), formats.stored(bank))


@pytest.mark.mesh(devices=2)
def test_a_placement_lays_an_fp8_releases_split_matrix_once_and_a_reload_reads_it_whole():
    """A placement whose tensor axis splits an FP8 release's experts' 384 inputs in two, inside a 128-deep
    step, lays them for its devices once (`coded_rows.laid_fp8_shares`), codes and scales split alike along
    the depth; one splitting 512 in two is left as it lies. A reload checks and places a tree as each lies
    whole (`whole_fp8_shares`), the laid one's codes where they lie and its scales whole."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.coded_rows import laid_fp8_shares, whole_fp8_shares

    mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec(None, None, 'tensor'))
    held = {f'w{depth}': _fp8_bank(np.random.default_rng(depth), depth, 256, 3) for depth in (384, 512)}
    whole = NamedSharding(mesh, PartitionSpec())
    placed = {name: dataclasses.replace(bank, codes=jax.device_put(bank.codes, split),
                                        scales=jax.device_put(bank.scales, whole))
              for name, bank in held.items()}
    laid = laid_fp8_shares(placed)
    assert laid['w384'].laid == (2, 384) and laid['w512'] is placed['w512']
    assert laid['w384'].codes.sharding.spec == PartitionSpec(None, None, 'tensor')
    assert laid['w384'].scales.sharding.spec == PartitionSpec(None, 'tensor', None)
    jax.tree.map(np.testing.assert_array_equal, whole_fp8_shares(laid), held)
    shapes = whole_fp8_shares(laid, shapes=True)
    assert jax.tree.map(lambda leaf: tuple(leaf.shape), shapes) == jax.tree.map(np.shape, held)
    assert shapes['w384'].codes.sharding == split
    assert shapes['w384'].scales.sharding.spec == PartitionSpec(None, None, None)


@pytest.mark.parametrize('owner', ['linear', 'experts'])
def test_a_laid_fp8_shares_product_lays_no_codes_a_call(owner):
    """Compiled for two Hoppers (`sm90`, compile-only) splitting an FP8 release's 384 inputs inside a step, a
    product of the matrix its placement laid (`Fp8Bank.laid_over`), its planes placed as laid, holds no FP8
    array as large as a layer's share of the codes but its parameters and the launch reading them, where one
    over the matrix as it lies whole lays that share into zeros every call, and a scanned stack's layer out of
    the stack first (row 21502: 64 MiB a decode step of Qwen3-30B-A3B's experts split four ways)."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected, lowered_for

    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import element_type

    depth, width = 384, 256
    layers, experts = (2, 4) if owner == 'experts' else (1, 1)
    whole = formats.Fp8Bank(np.zeros((layers * experts, width, depth), ml_dtypes.float8_e4m3fn),
                            np.ones((layers * experts, depth // 128, width), np.float32))

    def product(x, codes, scales, laid):
        bank = dataclasses.replace(whole, codes=codes, scales=scales, laid=laid)
        if owner == 'linear':
            return fp8_linear_product(x, 'fp8_128', jax.tree.map(lambda plane: plane[0], bank),
                                      ('mlp', 'embed'), out_dtype=x.dtype)
        kernel = Layered(jax.tree.map(lambda plane: plane.reshape(layers, experts, *plane.shape[1:]), bank),
                         jnp.int32(1))
        return fp8_experts_product(RoundedRows(x, 'fp8_128', x.dtype), None, kernel, EXPERT_AXES['down_proj'],
                                   jnp.asarray([3, 2, 2, 1], jnp.int32))

    def held(bank, scales) -> list[tuple[str, str]]:
        planes = (jax.ShapeDtypeStruct((8, depth), jnp.bfloat16),
                  *(jax.ShapeDtypeStruct(plane.shape, plane.dtype) for plane in (bank.codes, bank.scales)))
        specs = (None, PartitionSpec(None, None, 'tensor'), scales)
        with nn.logical_axis_rules(DEFAULT_RULES):
            compiled = lowered_for(functools.partial(product, laid=bank.laid), planes, 'sm90',
                                   Expected((('tensor', 2),), specs, frozenset())).compile()
        (module,) = hlo.compiled_modules(compiled)
        share, passed = experts * width * depth // 2, ('parameter', 'bitcast', 'get-tuple-element', 'tuple')
        return [(op.name, op.opcode) for op in hlo.instructions(module)
                if op.opcode not in (*passed, 'custom-call') and element_type(op.proto.shape) == 'f8e4m3fn'
                and np.prod(op.proto.shape.dimensions) >= share]

    assert held(whole, PartitionSpec()), 'a share laid every call'
    assert not held(whole.laid_over(2), PartitionSpec(None, 'tensor', None))


@pytest.mark.mesh(devices=2)
def test_a_reload_onto_an_explicit_tensor_meshs_laid_fp8_matrix_places_it_whole_and_lays_it_again():
    """A server's weights on an Explicit tensor mesh splitting an FP8 release's 384 inputs in two, inside a
    step, lie laid for its devices (`laid_fp8_shares`); a reload's whole matrix is checked against them as
    they lie whole, padded rows checked, placed whole and laid again (`engine.checked`, `zero_padded`,
    `reloaded`), its codes and scales split alike, and reads back, its record too, as it was handed."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.distributed.held_rows import NO_TABLES
    from dew.inference import engine
    from dew.nn.coded_rows import laid_fp8_shares, whole_fp8_shares

    mesh = jax.make_mesh((2,), ('tensor',), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec(None, None, 'tensor'))
    first, second = (_fp8_bank(np.random.default_rng(seed), 384, 256, 3) for seed in (0xC21, 0xC22))
    served = laid_fp8_shares({'kernel': dataclasses.replace(
        first, codes=jax.device_put(first.codes, split),
        scales=jax.device_put(first.scales, NamedSharding(mesh, PartitionSpec())))})
    assert served['kernel'].laid == (2, 384)
    incoming = {'kernel': second}
    held = engine.zero_padded(engine.checked(incoming, served), served, NO_TABLES)
    reloaded = engine.reloaded(held, served)
    assert reloaded['kernel'].laid == (2, 384)
    assert [plane.sharding.spec for plane in (reloaded['kernel'].codes, reloaded['kernel'].scales)] == [
        PartitionSpec(None, None, 'tensor'), PartitionSpec(None, 'tensor', None)]
    jax.tree.map(np.testing.assert_array_equal, whole_fp8_shares(reloaded), incoming)
    np.testing.assert_array_equal(np.asarray(reloaded['kernel'].decoded()), np.asarray(second.decoded()))
    jax.tree.map(np.testing.assert_array_equal, formats.stored(reloaded['kernel']), formats.stored(second))


def _fp8(seed: int, depth: int, width: int, count: int) -> formats.Fp8Bank:
    """`_fp8_bank`'s `count` matrices of an FP8 release, `depth` inputs deep, drawn from `seed`."""
    bank = _fp8_bank(np.random.default_rng(seed), depth, width, count)
    assert isinstance(bank, formats.Fp8Bank)
    return bank


def _planes(bank: formats.Fp8Bank) -> tuple[jax.Array, jax.Array]:
    """`bank`'s codes and scales as the devices hold them."""
    assert isinstance(bank.codes, jax.Array) and isinstance(bank.scales, jax.Array)
    return bank.codes, bank.scales


def _named(plane: jax.Array) -> jax.sharding.NamedSharding:
    """Where `plane` lies, a mesh's placement of it."""
    assert isinstance(plane.sharding, jax.sharding.NamedSharding)
    return plane.sharding


def _placed_fp8(bank: formats.Fp8Bank, mesh, depth) -> formats.Fp8Bank:
    """`bank` on `mesh`, its codes' depth split over the mesh axes `depth` and its scales whole, as a
    placement lays out a matrix whose depth its rules split."""
    from jax.sharding import NamedSharding, PartitionSpec

    leading = (None,) * (bank.codes.ndim - 1)
    return dataclasses.replace(bank, codes=jax.device_put(bank.codes, NamedSharding(mesh, PartitionSpec(
        *leading, depth))), scales=jax.device_put(bank.scales, NamedSharding(mesh, PartitionSpec())))


@pytest.mark.parametrize('malformed', ['its scales', 'its laid planes'])
def test_an_fp8_matrix_short_of_a_steps_scale_is_refused_laid_or_read_whole(malformed):
    """An FP8 release's matrix of 768 inputs holding five scales of its six 128-deep steps is refused as it is
    laid for four devices (`Fp8Bank.laid_over`), never laid with a zero scale under its last inputs; one laid
    whose planes lack the last step's scale is refused as it is read whole (`unlaid`), never read at a scale
    past them (row 21777)."""
    bank = jax.tree.map(jnp.asarray, _fp8(21777, 768, 256, 2))
    if malformed == 'its scales':
        with pytest.raises(ValueError):
            dataclasses.replace(bank, scales=bank.scales[:, :5]).laid_over(4)
        return
    laid = bank.laid_over(4)
    jax.tree.map(np.testing.assert_array_equal, laid.unlaid(), bank)
    with pytest.raises(ValueError):
        dataclasses.replace(laid, scales=laid.scales[:, :-1]).unlaid()


@pytest.mark.mesh(devices=2)
def test_a_laid_fp8_matrix_restores_from_its_whole_record_laid_as_its_template_lies():
    """A checkpoint holds an FP8 release's matrix laid for two devices whole (`formats.stored`); a restore
    asking for it as the placement lays it (its template the laid matrix's shapes and placements, a task's
    device copy's) asks the checkpoint for that whole record (`formats.record_of`) and rebuilds it laid as the
    template lies, its planes placed where the template's are (`formats.restored`, row 21775)."""
    from dew.nn.coded_rows import laid_fp8_shares

    mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    laid = laid_fp8_shares(_placed_fp8(_fp8(21775, 384, 256, 3), mesh, 'tensor'))
    assert laid.laid == (2, 384)
    template = jax.tree.map(
        lambda plane: jax.ShapeDtypeStruct(plane.shape, plane.dtype, sharding=plane.sharding), laid)
    record = formats.stored(laid)
    asked = formats.record_of(template, jax.ShapeDtypeStruct(record.form.shape, np.uint8))
    assert jax.tree.map(np.shape, asked) == jax.tree.map(np.shape, record)
    restored = formats.restored(template, record)
    assert isinstance(restored, formats.Fp8Bank) and restored.laid == laid.laid
    jax.tree.map(np.testing.assert_array_equal, restored, laid)
    assert [plane.sharding for plane in _planes(restored)] == [plane.sharding for plane in _planes(laid)]


@pytest.mark.mesh(devices=4)
def test_a_placement_over_tensor_and_sequence_lays_an_fp8_matrix_for_the_shares_a_server_reads():
    """A placement splitting an FP8 release's 384 inputs over its tensor and sequence axes lays them for the
    two tensor devices a server's run splits them over, which splits nothing over the sequence axis
    (`sharding.whole`, `mesh.splitting_axes`), its codes where they lie and its scales over the tensor axis
    alone (row 21772: laid for four, it was read in two shares and refused). A Linear's product over a matrix
    laid for another count of shares reads it as it lies whole, as one over the matrix whole computes."""
    from jax.sharding import PartitionSpec

    from dew.mesh import SEQUENCE_AXIS
    from dew.nn.coded_rows import laid_fp8_shares

    bank = _fp8(21772, 384, 256, 3)
    mesh = MeshSpec(tensor=2, sequence=2).build(jax.devices()[:4])
    laid = laid_fp8_shares(_placed_fp8(bank, mesh, ('tensor', SEQUENCE_AXIS)))
    assert laid.laid == (2, 384)
    codes, scales = _planes(laid)
    assert _named(codes).spec == PartitionSpec(None, None, ('tensor', SEQUENCE_AXIS))
    assert _named(scales).spec == PartitionSpec(None, 'tensor', None)
    jax.tree.map(np.testing.assert_array_equal, laid.unlaid(), bank)

    matrix = jax.tree.map(lambda plane: plane[0], bank)
    x = jnp.asarray(np.random.default_rng(21772).standard_normal((8, 384)), jnp.float32)

    def product(x, matrix=matrix):
        return fp8_linear_product(x, 'fp8_128', matrix, ('mlp', 'embed'), out_dtype=x.dtype)

    whole = jax.jit(product)(x)
    with jax.set_mesh(MeshSpec(tensor=2).build(jax.devices()[:2])), nn.logical_axis_rules(DEFAULT_RULES):
        other = jax.jit(functools.partial(product, matrix=matrix.laid_over(4)))(x)
    assert_rows_near(np.asarray(other), np.asarray(whole), 'a matrix laid for four read in two', scaled=1e-6)


@pytest.mark.parametrize('split', [
    pytest.param('two devices', marks=pytest.mark.mesh(devices=2)),
    pytest.param('an Explicit axis of four', marks=pytest.mark.mesh(devices=4))])
def test_unrounded_rows_read_a_laid_fp8_banks_planes_where_they_lie(split):
    """Rows no FP8 rounds (the down projection a model leaves unrounded beside its rounded gate and up,
    `CausalTransformer.with_expert_inputs`) through an FP8 release's experts laid for the two devices
    splitting their 384 inputs inside a step read each device's planes as they lie, the rows laid alike
    (`expert_shares.laid_depth`, row 21776: each device's share was read as the whole laid bank and
    refused), and compute what the experts whole compute, forward and back. Their features split over an
    Explicit tensor axis of four (MiniMax-M2's experts' 24 hidden features, a rounded gate's and up's
    output), each device lays its own share of them within its product (`coded_rows.share_laid`, row 21822:
    the rows were laid whole before the map, cut into shares of an Explicit axis's share, and refused)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    explicit = split != 'two devices'
    depth, shares = (24, 4) if explicit else (384, 2)
    rng = np.random.default_rng(21776)
    bank = _fp8(21776, depth, 256, 4)
    x = jnp.asarray(rng.standard_normal((12, depth)), jnp.float32)
    moved = jnp.asarray(rng.standard_normal((12, 256)), jnp.float32)
    sizes = jnp.asarray([5, 0, 4, 3], jnp.int32)

    def both(x, bank):
        out, pull = jax.vjp(lambda x: expert_projection(x, bank, sizes, jnp.float32, 'xla', None,
                                                        weight_axes=EXPERT_AXES['down_proj']), x)
        return out, pull(moved)[0]

    whole = jax.jit(functools.partial(both, bank=bank))(x)
    mesh = (jax.make_mesh((4,), ('tensor',), axis_types=(AxisType.Explicit,), devices=jax.devices()[:4])
            if explicit else MeshSpec(tensor=2).build(jax.devices()[:2]))
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        rows = jax.device_put(x, NamedSharding(mesh, PartitionSpec(None, 'tensor'))) if explicit else x
        laid = jax.jit(functools.partial(both, bank=bank.laid_over(shares)))(rows)
    for name, one, held in zip(('value', 'gradient'), whole, laid, strict=True):
        assert_rows_near(np.asarray(held), np.asarray(one), f'unrounded rows, {name}', scaled=1e-5)


@pytest.mark.mesh(devices=2)
def test_a_reload_from_a_scanned_stores_laid_fp8_rows_checks_their_shapes_and_places_them_as_they_lie():
    """A per-layer server's FP8 release's matrices laid for two devices reload from a scanned store's banks
    laid alike, each layer's row read only as it is read (`layer_names.StoredRow`, row 21773): checked by
    their shapes, each leaf as handed, none read or moved before the reload's agreement (`engine.checked`,
    `zero_padded`, row 21774), then placed plane for plane as they lie, reading back as the store's layers."""
    from dew.distributed.held_rows import NO_TABLES
    from dew.inference import engine
    from dew.nn.backbones.layer_names import StoredRow
    from dew.nn.coded_rows import laid_fp8_shares, whole_fp8_shares

    mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    stack = jax.tree.map(lambda plane: plane.reshape(2, 3, *plane.shape[1:]), _fp8(21773, 384, 256, 6))
    stacked = laid_fp8_shares(_placed_fp8(stack, mesh, 'tensor'))
    old = _fp8(21774, 384, 256, 3)
    served = {f'layers_{layer}': {'kernel': laid_fp8_shares(_placed_fp8(old, mesh, 'tensor'))}
              for layer in range(2)}
    incoming = {f'layers_{layer}': {'kernel': dataclasses.replace(
        stacked, codes=StoredRow(stacked.codes, (layer,)), scales=StoredRow(stacked.scales, (layer,)))}
        for layer in range(2)}
    held = engine.zero_padded(engine.checked(incoming, served), served, NO_TABLES)
    assert all(new is given
               for new, given in zip(jax.tree.leaves(held), jax.tree.leaves(incoming), strict=True))
    reloaded = engine.reloaded(held, served)
    for layer in range(2):
        bank = reloaded[f'layers_{layer}']['kernel']
        assert bank.laid == (2, 384)
        jax.tree.map(np.testing.assert_array_equal, whole_fp8_shares(bank),
                     jax.tree.map(lambda plane, layer=layer: plane[layer], stack))


@pytest.mark.parametrize('tensor', [pytest.param(2, marks=pytest.mark.mesh(devices=4)),
                                    pytest.param(8, marks=pytest.mark.mesh(devices=8))],
                         ids=['two others', 'eight'])
def test_a_prefill_meshs_copy_of_a_laid_fp8_matrix_lies_laid_for_its_own_devices(tensor):
    """A server's FP8 release's matrix laid for its two tensor devices is copied to its prefill mesh's two
    others laid for those once (`PrefillMesh.copied`), where each prefill laid its devices' shares anew (row
    21778), and reads back as the server's. A prefill mesh of eight, splitting its 384 inputs into eight
    shares, takes it whole and lays it for them once (`coded_rows.fp8_moved_to`, row 21821: its four rows of
    scales were moved by their spec onto eight devices, which no placement takes)."""
    from dew.inference.serving_apart import PrefillMesh
    from dew.nn.coded_rows import laid_fp8_shares, whole_fp8_shares

    decoding = MeshSpec(tensor=2).build(jax.devices()[:2])
    prefill = MeshSpec(tensor=tensor).build(jax.devices()[2:4] if tensor == 2 else jax.devices()[:8])
    bank = _fp8(21778, 384, 256, 3)
    served = {'kernel': laid_fp8_shares(_placed_fp8(bank, decoding, 'tensor'))}
    copied = PrefillMesh(prefill, decoding, served).variables['kernel']
    assert isinstance(copied, formats.Fp8Bank) and copied.laid == (tensor, 384)
    assert _named(_planes(copied)[0]).mesh == prefill
    jax.tree.map(np.testing.assert_array_equal, whole_fp8_shares(copied), bank)


@pytest.mark.mesh(devices=2)
def test_a_reload_of_a_laid_fp8_matrix_short_of_its_scales_is_refused_at_its_preflight():
    """A reload of an FP8 release's matrix laid for two devices whose planes lack a share's last scales is
    refused at its preflight by the shapes its laid planes hold (`engine.checked`, row 21819: they passed as
    the whole shapes its statics made, and its placement padded the missing scales with zeros as a host
    table's rows)."""
    from dew.inference import engine
    from dew.nn.coded_rows import laid_fp8_shares

    mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    served = {'kernel': laid_fp8_shares(_placed_fp8(_fp8(21819, 384, 256, 3), mesh, 'tensor'))}
    laid = laid_fp8_shares(_placed_fp8(_fp8(21820, 384, 256, 3), mesh, 'tensor'))
    _, scales = _planes(laid)
    with pytest.raises(ValueError):
        engine.checked({'kernel': dataclasses.replace(laid, scales=scales[:, :-1])}, served)


@pytest.mark.mesh(devices=2)
def test_whole_fp8_banks_reload_from_a_runs_rows_laid_for_their_devices_a_row_at_a_time():
    """A scanned server's whole FP8 banks reloaded from a run's rows each laid for two devices, still to stack
    (`layer_names.Stacked`): each row is read whole as it lies (`coded_rows.fp8_reloaded`, row 21820: the
    stack's planes were unlaid whole, which read no plane's dtype and refused), the bank reading back as the
    rows' matrices."""
    from dew.inference import engine
    from dew.nn.backbones.layer_names import Stacked
    from dew.nn.coded_rows import laid_fp8_shares

    mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    banks = [_fp8(seed, 384, 256, 3) for seed in (21820, 21821)]
    rows = [laid_fp8_shares(_placed_fp8(bank, mesh, 'tensor')) for bank in banks]
    stack = jax.tree.map(lambda *planes: jnp.stack(planes), *banks)
    incoming = {'kernel': dataclasses.replace(rows[0], codes=Stacked(tuple(row.codes for row in rows), (2,)),
                                              scales=Stacked(tuple(row.scales for row in rows), (2,)))}
    served = {'kernel': jax.tree.map(jnp.zeros_like, stack)}
    reloaded = engine.reloaded(engine.checked(incoming, served), served)['kernel']
    assert isinstance(reloaded, formats.Fp8Bank) and reloaded.laid is None
    jax.tree.map(np.testing.assert_array_equal, reloaded, stack)


@pytest.mark.mesh(devices=2)
def test_a_laid_fp8_matrix_on_an_explicit_axis_is_recorded_where_its_restore_asks_for_it():
    """A checkpoint's record of an FP8 release's matrix laid for an Explicit tensor axis's two devices lies
    where a restore asks for it (`formats.record_of` of the matrix and of its template alike, `Fp8Bank.whole`,
    row 21823: the save held its codes whole along the axis, the restore asked them split, and a local
    restore's placement check refused it), and restores laid as the template lies."""
    from jax.sharding import AxisType

    from dew.nn.coded_rows import laid_fp8_shares

    mesh = jax.make_mesh((2,), ('tensor',), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    laid = laid_fp8_shares(_placed_fp8(_fp8(21823, 384, 256, 3), mesh, 'tensor'))
    assert laid.laid == (2, 384)
    template = jax.tree.map(
        lambda plane: jax.ShapeDtypeStruct(plane.shape, plane.dtype, sharding=plane.sharding), laid)
    record = formats.stored(laid)
    asked = formats.record_of(template, jax.ShapeDtypeStruct(record.form.shape, np.uint8))
    assert [plane.sharding for plane in (record.codes, record.scales)] == [
        plane.sharding for plane in (asked.codes, asked.scales)]
    restored = formats.restored(template, record)
    assert isinstance(restored, formats.Fp8Bank) and restored.laid == laid.laid
    jax.tree.map(np.testing.assert_array_equal, restored, laid)


@pytest.mark.mesh(devices=2)
def test_a_load_and_a_source_hold_one_laid_copy_of_an_fp8_releases_split_matrices():
    """A task's own device copy of an FP8 release whose tensor axis splits matrices inside their 128-deep
    steps (MiniMax-M2's experts' 24 hidden features over two) lies laid for its devices, the one copy its
    generations, a server's steps and an export read (`TextGeneration.placed`, its `variables` themselves):
    a source's load (`dew.pipeline`, row 21779: it held the unlaid copy beside a laid one) and a run's load
    restoring its weights (`_restored`, row 21771: its copy lay unlaid until a reload laid it, under programs
    compiled for it unlaid), straight onto its placement or, where it decodes narrower than the run stored
    them (the fixture's fp32 weights), onto the host first, its device copy placed from there."""
    from jax.sharding import Mesh
    from jax.typing import DTypeLike

    import dew
    from dew.batch import Variables
    from dew.distributed.host import HostPlacement
    from dew.inference.tasks import SavedRun, TextGeneration
    from dew.interop import PretrainedDecoder
    from dew.interop.source_options import SourceOptions
    from dew.interop.weights import Storage

    directory = str(FIXTURES.parent / 'hf/minimax-m2-fp8-tiny')

    def banks(tree) -> list[formats.Fp8Bank]:
        return [leaf for leaf in jax.tree.leaves(tree[QUANTIZATION], is_leaf=lambda leaf: isinstance(
            leaf, formats.Fp8Bank)) if isinstance(leaf, formats.Fp8Bank)]

    def laid(task: TextGeneration) -> bool:
        """Whether the task's device copy lays a matrix its placement splits inside a step."""
        return any(bank.laid is not None for bank in banks(task.placed))

    def held_once(task: TextGeneration) -> bool:
        """Whether that copy is the one the task holds, laid."""
        return laid(task) and all(new is given for new, given in zip(
            jax.tree.leaves(banks(task.placed)), jax.tree.leaves(banks(task.variables)), strict=True))

    # The tiny release's matrices split as a released one's are, however few their entries.
    mesh, layout = MeshSpec(tensor=2), Layout(min_shard=1, tolerance=1.0)
    source = dew.pipeline(directory, mesh=mesh, layout=layout, options=SourceOptions(packed_weights=True))
    assert isinstance(source, TextGeneration)
    loaded = Pretrained.load(directory, dtype='bfloat16', packed_weights=True, mesh=mesh, layout=layout)
    assert isinstance(loaded, PretrainedDecoder)
    task = loaded.text_generation()
    # The run's saved weights as a read onto the host holds them, and where its step placed each.
    saved = jax.device_get(loaded.variables)
    shardings = jax.tree.map(lambda leaf: leaf.sharding, loaded.variables)

    @dataclasses.dataclass(frozen=True)
    class Run(SavedRun):
        """A run whose saved weights are the release's, its step placing each where the release's load did."""

        def stored(self, *, ema: bool | None) -> Variables:
            del ema
            return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype), saved)

        def variables(self, *, ema: bool | None, mesh: MeshSpec | Mesh | None = None,
                      layout: Layout | None = None, param_dtype: DTypeLike | Storage | None = None,
                      parameter_roots: tuple[tuple[str, ...], ...] = (), on_host: bool = False) -> Variables:
            del ema, mesh, layout, param_dtype, parameter_roots
            return saved if on_host else loaded.variables

        def placement(self, *, mesh: MeshSpec | Mesh | None = None, layout: Layout | None = None
                      ) -> HostPlacement:
            del mesh, layout
            return HostPlacement(task.mesh, shardings=shardings)

    # Through the host where the task's bfloat16 decode narrows the fp32 weights the run stored, its weights
    # held there; straight onto the devices where the load stores them in bfloat16, the device copy the
    # weights it holds.
    hosted = task._restored(Run(directory, {}, 0), task.model, ema=None, mesh=mesh, layout=layout,
                            param_dtype=None)
    direct = task._restored(Run(directory, {}, 0), task.model, ema=None, mesh=mesh, layout=layout,
                            param_dtype='bfloat16')
    on_host = all(isinstance(leaf, np.ndarray) for leaf in jax.tree.leaves(banks(hosted.variables)))
    assert (held_once(source), laid(hosted) and on_host, held_once(direct)) == (True, True, True)


class _ColumnReader(nn.Module):
    """A biased 256-column Linear's first 64 columns, read apart or taken of its whole call."""

    whole: bool = False

    @nn.compact
    def __call__(self, x):
        layer = Dense(256, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16, name='packed')
        read = None if self.whole else column_product(layer, x, [(0, 64)])
        return layer(x)[..., :64] if read is None else read


def _launched_widths(call, x) -> set[int]:
    """The widths of the grouped products `call(x)` launches on an H100."""
    with generation.assumed('sm90'):
        graph = jax.make_jaxpr(call)(x)
    return {each.outvars[0].aval.shape[-1] for each in equations(graph)
            if each.primitive.name == 'composite' and each.params['name'] == 'rime.grouped_gmm'}


@pytest.mark.parametrize('stated', ['model', 'scope', 'scope around a model rounding another'])
def test_a_packed_linears_columns_round_their_rows_as_its_whole_call(stated):
    """A parent reading some columns of a biased Linear held as FP8 codes gets those of its whole call, its
    rows rounded, whether a model, a caller's scope or a scope around a model that rounds another Linear's
    states the rounding, by a launch over those columns alone; and a recipe that takes the Linear is refused
    by that read as by the call."""
    bank = _fp8_bank(np.random.default_rng(0xC01), 256, 256)
    site, scoped = 'packed' if stated == 'model' else 'another', stated != 'model'
    record = InputQuantization(sites=((site, 'fp8_rows'),), rows='fp8_128')

    x = jnp.asarray(np.random.default_rng(3).standard_normal((128, 256)), jnp.bfloat16)
    marks = {} if scoped else record.declared()['packed']
    variables = {QUANTIZATION: {'packed': {**marks, 'kernel': bank}},
                 'params': {'packed': {'bias': jnp.arange(256, dtype=jnp.bfloat16)}}}

    apart, called = (each if stated == 'scope' else record.apply(each)
                     for each in (_ColumnReader(), _ColumnReader(whole=True)))

    def run(x, model, *roles):
        recipe = LowPrecision(recipe='nvfp4', roles=roles)
        with (run_precision(Numerics(DTYPE_PRESETS['bf16-mixed'], low_precision=recipe)),
              projection_role('mixer'), INPUT_ROWS('fp8_128') if scoped else contextlib.nullcontext()):
            return jnp.asarray(model.apply(variables, x), jnp.float32)

    launched = [_launched_widths(lambda x, model=model: run(x, model, 'mlp'), x) for model in (apart, called)]
    assert launched == [{64}, {256}]
    assert_rows_near(np.asarray(run(x, apart, 'mlp')), np.asarray(run(x, called, 'mlp')),
                     'columns read apart', scaled=2.0**-7)
    with pytest.raises(RecipeRefused):
        run(x, apart, 'mixer')


def test_a_rule_over_a_linear_held_as_fp8_codes_is_refused_by_its_call_and_its_column_read():
    """A Linear multiplying an FP8 release's own codes refuses a Qwix rule over it, whose quantized kernel
    its launch would pass by, in its whole call and where a parent reads its columns apart; a rule over
    another layer leaves both their launches."""
    qwix = pytest.importorskip('qwix')
    variables = {QUANTIZATION: {'packed': {'kernel': _fp8_bank(np.random.default_rng(0xC02), 256, 256)}},
                 'params': {'packed': {'bias': jnp.arange(256, dtype=jnp.bfloat16)}}}
    x = jnp.asarray(np.random.default_rng(4).standard_normal((128, 256)), jnp.bfloat16)

    def widths(whole, path):
        provider = qwix.QtProvider([qwix.QtRule(module_path=path, weight_qtype=jnp.int8)])
        model = qwix.quantize_model(_ColumnReader(whole=whole), provider)
        with INPUT_ROWS('fp8_128'):
            return _launched_widths(lambda x: model.apply(variables, x), x)

    for whole, width in ((False, 64), (True, 256)):
        with pytest.raises(RuleRefused):
            widths(whole, 'packed')
        assert widths(whole, 'another') == {width}


@pytest.mark.mesh(devices=2)
def test_an_fp8_bank_split_by_its_experts_refuses_the_launch_a_run_names():
    """An expert axis no exchange maps leaves no device the matrices of its rows: XLA's product runs, the
    route saying why, and a run that names Rime's launch is refused it, its choice never replaced."""
    shape = jax.ShapeDtypeStruct
    bank = formats.Fp8Bank(shape((4, 256, 256), jnp.float8_e4m3fn), shape((4, 2, 256), jnp.float32))
    x, sizes = shape((8, 256), jnp.bfloat16), shape((4,), jnp.int32)

    def product(x, bank, sizes):
        return fp8_experts_product(RoundedRows(x, 'fp8_128', x.dtype), None, bank, EXPERT_AXES['gate_proj'],
                                   sizes)

    mesh = generation.gpu_mesh(MeshSpec(expert=2).build(jax.devices()[:2]), 'sm90')
    with (generation.assumed('sm90'), jax.sharding.use_abstract_mesh(mesh),
          nn.logical_axis_rules(DEFAULT_RULES), generation.routes() as routes):
        jax.make_jaxpr(product)(x, bank, sizes)
        with generation.chosen(blockwise_fp8='rime'), pytest.raises(KernelRefused):
            jax.make_jaxpr(product)(x, bank, sizes)
    split = next(route for route in routes if route.choice is generation.Choice.BLOCKWISE_FP8)
    assert split.kernel == 'xla' and split.refusal is not None and split.refusal.code == 'placement', split


@pytest.mark.parametrize('form', ['fp8_128', 'nvfp4'])
def test_a_recipe_taking_a_packed_linear_is_refused(form):
    """A run's low-precision recipe multiplies the Linears of its roles itself: one whose kernel is held as a
    checkpoint's codes is refused under a recipe that takes it, never served past it, and runs under one that
    leaves it."""
    layer, x = Dense(256, use_bias=False, dtype=jnp.bfloat16), jnp.ones((128, 256), jnp.bfloat16)
    kernel = np.random.default_rng(5).standard_normal((256, 256), np.float32)
    bank = (_fp8_bank(np.random.default_rng(5), 256, 256) if form == 'fp8_128'
            else formats.NvFp4.quantized(jnp.asarray(kernel)))

    def under(*roles):
        recipe = LowPrecision(recipe='nvfp4', roles=roles)
        with (run_precision(Numerics(DTYPE_PRESETS['bf16-mixed'], low_precision=recipe)),
              projection_role('mixer'), INPUT_ROWS(form) if form == 'fp8_128' else contextlib.nullcontext()):
            return layer.apply({QUANTIZATION: {'kernel': bank}}, x)

    under('mlp')
    with pytest.raises(RecipeRefused):
        under('mixer')


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize('experts', [False, True], ids=['linear', 'experts'])
def test_the_parts_of_a_split_fp8_banks_input_gradient_add_before_they_round(experts):
    """Each device forms the input's gradient of its own share of a bank's columns: where two large parts
    cancel, the small one beside them is the gradient, which a part rounded to bf16 by itself has lost."""
    bank = formats.Fp8Bank(jnp.ones((1, 256, 128), jnp.float8_e4m3fn), jnp.ones((1, 1, 256), jnp.float32))
    moved = jnp.zeros((4, 256), jnp.bfloat16).at[:, jnp.asarray([0, 1, 128])].set(
        jnp.asarray([1, 2.0**-12, -1], jnp.bfloat16))

    def product(x):
        if experts:
            return fp8_experts_product(RoundedRows(x, 'fp8_128', x.dtype), None, bank,
                                       EXPERT_AXES['gate_proj'], jnp.asarray([4], jnp.int32))
        return fp8_linear_product(x, 'fp8_128', jax.tree.map(lambda plane: plane[0], bank), ('embed', 'mlp'),
                                  out_dtype=x.dtype)

    with jax.set_mesh(MeshSpec(tensor=2).build(jax.devices()[:2])), nn.logical_axis_rules(DEFAULT_RULES):
        back = jax.jit(lambda x: jax.vjp(product, x)[1](moved)[0])(jnp.ones((4, 128), jnp.bfloat16))
    np.testing.assert_array_equal(back.astype(jnp.float32), 2.0**-12)


def _coded_layer_traced(form: str, *, precision=None, named: dict | None = None, target: str = 'sm103',
                        altered: Callable = lambda bank: bank):
    """A layer whose release rounds its inputs to its packed banks' `form` (each as `altered` leaves it),
    traced for `target` under `precision`, `named` the kernels the run names: its program and the expert
    products' routes."""
    import dew.kernels

    experts, width, inner, tokens, shape = 8, 1024, 2048, 16, jax.ShapeDtypeStruct

    def fp8(x):
        # An FP8 release's bank (`formats.Fp8Bank`): its codes K-last, a scale a 128-deep block of a column.
        return formats.Fp8Bank(jnp.swapaxes(x, -1, -2).astype(jnp.float8_e4m3fn),
                               jnp.ones((x.shape[0], x.shape[1] // 128, x.shape[2]), jnp.float32))

    pack = {'nvfp4': formats.NvFp4.quantized, 'mxfp8': formats.MxFp8Bank.of, 'fp8_128': fp8}[form]
    banks = {name: {'kernel': altered(jax.eval_shape(pack, shape(sides, jnp.bfloat16)))} for name, sides in (
        ('gate_proj', (experts, width, inner)), ('up_proj', (experts, width, inner)),
        ('down_proj', (experts, inner, width)))}
    layer = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, input_format=form,
                      activation=Situ(GATE_CAP, UP_CAP) if form == 'nvfp4' else 'swiglu',
                      dtype=jnp.bfloat16, precision=precision)
    with (generation.assumed(target), nn.logical_axis_rules(DEFAULT_RULES), dew.kernels.use(**named or {}),
          generation.routes() as routes):
        graph = jax.make_jaxpr(lambda banks, *call: layer.apply({QUANTIZATION: banks}, *call))(
            banks, shape((tokens, width), jnp.bfloat16), shape((tokens, 2), jnp.float32),
            shape((tokens, 2), jnp.int32))
    return graph, [route for route in routes if route.choice in EXPERT_PRODUCTS]


@pytest.mark.parametrize("form", ["nvfp4", "mxfp8"])
def test_a_coded_layer_named_apart_runs_its_products_apart(form):
    """A layer whose launches take its rows' codes, the run naming the grouped products apart
    (`Kernels(grouped_matmul='apart')`): its composition, answered by the layer, no launch of it planned or
    run (its rows coded by none), its three products each its own call under its own selector, which may
    take a launch of its own (row 21581); left to its selectors, the layer launches whole over the codes,
    or, where none takes it (a Hopper's), runs XLA's program, the launches' refusal said, as it does named
    onto Rime's there."""
    def layer(routes) -> list:
        return [route for route in routes if route.site.startswith('dew.nn.kernels.coded_launches')]

    assert _rows_coded(_coded_layer_traced(form)[0]) == 2
    for target in ('sm103', 'sm90'):
        graph, routes = _coded_layer_traced(form, target=target, named={'grouped_matmul': 'apart'})
        assert _rows_coded(graph) == 0 and not layer(routes), routes
        assert len(routes) >= 3 and all(route.kernel != 'apart' for route in routes), routes
    for named in (None, 'rime'):
        _, routes = _coded_layer_traced(form, target='sm90', named=named and {'grouped_matmul': named})
        assert [(each.kernel, each.refusal is not None) for each in layer(routes)] == [('xla', True)], routes


@pytest.mark.parametrize("form", ["nvfp4", "mxfp8"])
def test_a_coded_layer_declaring_a_dot_algorithm_computes_it(form):
    """A layer declaring a dot algorithm its launches do not compute (F16_F16_F16: half-precision sums)
    hands its products to their own selectors, its launches' refusal said (each product's sums the
    algorithm's, `test_a_coded_layer_declaring_half_sums_takes_them_in_each_projection`); one declaring
    none launches over its rows' codes (row 21582)."""
    graph, routes = _coded_layer_traced(form, precision=jax.lax.DotAlgorithmPreset.F16_F16_F16)
    assert _rows_coded(_coded_layer_traced(form)[0]) == 2
    assert _rows_coded(graph) == 0
    said = [route.refusal.code for route in routes if route.refusal is not None]
    assert 'precision' in said, routes
    if form == 'nvfp4':
        assert {route.kernel for route in routes if route.choice == 'nvfp4'} == {'xla'}, routes


@pytest.mark.parametrize("projection", ["gate_proj", "up_proj", "down_proj"])
@pytest.mark.parametrize("form", ["nvfp4", "mxfp8", "fp8_128"])
def test_a_coded_layer_declaring_half_sums_takes_them_in_each_projection(form, projection):
    """A coded layer declaring half-precision sums (F16_F16_F16) sums each projection's products as halves
    (row 21582): one projection's four products of 28672, which a half holds, add past FP16's largest, the
    rest of the layer finite whatever that sum is (a gate's past it scaled down by its up, an up's by a
    gate's silu of -8, a down's of four hidden units of silu(1)), so the layer's output is not finite under
    the declaration and is under none."""
    experts, width, hidden, tokens, large = 2, 256, 256, 4, 448.0 * 64
    weights = {name: np.zeros((experts, *((hidden, width) if name == 'down_proj' else (width, hidden))),
                              np.float32) for name in ('gate_proj', 'up_proj', 'down_proj')}
    # The rows are ones: each projection's first hidden unit (four for a down's sum) reads them.
    small = {'gate_proj': {'gate_proj': 2.0**-4, 'up_proj': 2.0**-4}, 'up_proj': {'gate_proj': -8.0},
             'down_proj': {}}[projection]
    units = 4 if projection == 'down_proj' else 1
    weights['gate_proj'][0, 0, :units] = small.get('gate_proj', 1.0)
    weights['up_proj'][0, 0, :units] = small.get('up_proj', 1.0)
    weights['down_proj'][0, :units, :] = 1.0
    if projection == 'down_proj':
        weights['down_proj'][0, :units, :] = large
    else:
        weights[projection][0, :, 0] = 0.0
        weights[projection][0, 0:4 * 64:64, 0] = large

    def fp8(w):
        # An FP8 release's bank (`formats.Fp8Bank`): codes K-last under one scale of 64, which a large
        # weight's code of 448 takes.
        scale = 64.0 if np.abs(w).max() == large else 1.0
        return formats.Fp8Bank(np.swapaxes(w / scale, -1, -2).astype(ml_dtypes.float8_e4m3fn),
                               np.full((w.shape[0], w.shape[1] // 128, w.shape[2]), scale, np.float32))

    pack = {'nvfp4': formats.NvFp4.quantized, 'mxfp8': formats.MxFp8Bank.of, 'fp8_128': fp8}[form]
    banks = {name: {'kernel': pack(jnp.asarray(w, jnp.bfloat16) if form != 'fp8_128' else w)}
             for name, w in weights.items()}
    call = (jnp.ones((tokens, width), jnp.bfloat16), jnp.ones((tokens, 1), jnp.float32),
            jnp.zeros((tokens, 1), jnp.int32))

    def out(precision):
        layer = ExpertMLP(num_experts=experts, hidden_features=hidden, out_features=width, input_format=form,
                          dtype=jnp.bfloat16, precision=precision)
        # As an accelerator sums under a stated algorithm, where a test CPU's wide arithmetic sums in float64
        # whatever it states (`dew.nn.precision.FP32_SUMS`).
        with jax.default_matmul_precision(FP32_SUMS) if precision else contextlib.nullcontext():
            return np.isfinite(np.asarray(layer.apply({QUANTIZATION: banks}, *call), np.float32))

    assert out(None).all()
    assert not out(jax.lax.DotAlgorithmPreset.F16_F16_F16).all()


def test_a_product_over_an_fp8_bank_of_scales_its_codes_do_not_take_refuses_it():
    """`gemm` over an FP8 release's bank whose scales are not a 128-deep block's of each column (`[1, 1, 1]`
    beside codes `[1, 128, 128]`) refuses it before any route or layer of it is read (`Fp8Bank.checked`),
    where its decode would broadcast one scale over every column (row 21700)."""
    bank = formats.Fp8Bank(np.ones((1, 128, 128), ml_dtypes.float8_e4m3fn), np.ones((1, 1, 1), np.float32))
    with pytest.raises(ValueError):
        jax.eval_shape(lambda x: gemm.gemm(x, bank, jnp.asarray([4], jnp.int32), out_dtype=jnp.bfloat16),
                       jax.ShapeDtypeStruct((4, 128), jnp.bfloat16))


@pytest.mark.parametrize("form", ["nvfp4", "mxfp8"])
def test_a_coded_layer_refuses_banks_another_encoder_packed_before_its_launches(form):
    """A coded layer over banks another encoder packed (their form's digest not this Dew's) is refused at its
    admission (`coded_experts`), before its launches over their codes, which read the words as this Dew
    packs them, are chosen (row 21700)."""
    def another(bank):
        return dataclasses.replace(bank, form=bytes([bank.form[0] ^ 1, *bank.form[1:]]))

    with pytest.raises(ValueError):
        _coded_layer_traced(form, altered=another)


@pytest.mark.parametrize("stated", ["nvfp5", {"up_proj": "nvfp5"}, "fp80"],
                         ids=["a format", "a projection's", "past FP8's names"])
def test_an_expert_layer_refuses_a_row_format_no_rounding_names(stated):
    """An expert layer's input rows named a format no rounding names (`coded_rows.row_format`), for every
    projection or one, are refused as a mixture's are (row 21709), never rounded as NVFP4 or read as an FP8
    format's."""
    layer = ExpertMLP(num_experts=2, hidden_features=128, out_features=128, input_format=stated,
                      dtype=jnp.bfloat16)
    call = (jax.ShapeDtypeStruct((4, 128), jnp.bfloat16), jax.ShapeDtypeStruct((4, 1), jnp.float32),
            jax.ShapeDtypeStruct((4, 1), jnp.int32))
    with pytest.raises(ValueError):
        jax.eval_shape(lambda *call: layer.init(jax.random.key(0), *call), *call)


@pytest.mark.parametrize('form', ['fp8_128', 'nvfp4'])
def test_a_declared_product_of_coded_rows_multiplies_their_values_whole_forward_and_back(form):
    """A trainable bank's product of rows rounded to `form` (FP8 in blocks of 128, its values' rest beside
    them; NVFP4, a scale a row), the layer in bfloat16 declaring F32_F32_F32 (which no launch computes): the
    rows' values whole times the bank, rounded once to bfloat16; the bank's gradient the product of those
    values with the cotangent, and the rows' the cotangent's with the bank, their rounding passed straight
    through whole, in fp32 (row 21602)."""
    from dew.nn.coded_experts import _coded_projection
    from dew.nn.coded_rows import RoundedRows, coded_rows

    rows, depth, width, sizes = 12, 256, 16, (5, 7)
    rng = np.random.default_rng(21602)
    x = jnp.asarray(rng.standard_normal((rows, depth)) * np.exp2(rng.integers(-4, 5, (rows, 1))), jnp.float32)
    kernel = jnp.asarray(rng.standard_normal((len(sizes), depth, width)), jnp.float32)
    cotangent = jnp.asarray(rng.standard_normal((rows, width)), jnp.bfloat16)

    def product(x, kernel):
        return _coded_projection(RoundedRows(x, form, jnp.bfloat16), None, kernel, 'up_proj',
                                 group_sizes=jnp.asarray(sizes, jnp.int32), compute=jnp.bfloat16,
                                 implementation='auto', precision=jax.lax.DotAlgorithmPreset.F32_F32_F32,
                                 owned=False)

    out, pull = jax.vjp(product, x, kernel)
    dx, dk = pull(cotangent)
    coded = coded_rows(x, form, jnp.bfloat16)
    whole = np.asarray(coded.values, np.float64)
    whole = whole if coded.rest is None else whole + np.asarray(coded.rest, np.float64)
    whole = whole if coded.scales is None else whole * np.asarray(coded.scales, np.float64)[:, None]
    of = np.repeat(np.arange(len(sizes)), sizes)
    matrices, moved = np.asarray(kernel, np.float64)[of], np.asarray(cotangent, np.float64)
    assert_rows_near(np.asarray(out, np.float32), np.einsum('rd,rdw->rw', whole, matrices), 'declared rows',
                     scaled=2.0**-7)
    learned = np.stack([whole[of == at].T @ moved[of == at] for at in range(len(sizes))])
    assert_rows_near(np.asarray(dk, np.float32).reshape(-1, width), learned.reshape(-1, width),
                     'bank gradient', scaled=2.0**-16)
    assert_rows_near(np.asarray(dx, np.float32), np.einsum('rw,rdw->rd', moved, matrices), 'rows gradient',
                     scaled=2.0**-16)


def test_a_coded_layer_declaring_a_dot_algorithm_multiplies_its_rows_values_whole():
    """A layer rounding its inputs to NVFP4 over packed banks, declaring a dot algorithm (F32_F32_F32, which
    no launch computes), multiplies its rows' values whole, each row's scale in them (`_realized`), as it
    does its banks' (row 21602): what its codes' products, each row's scale after its sums, compute, to
    bfloat16's rounding of its rows."""
    experts, width, inner, tokens = 4, 256, 256, 24
    x, *kernels = normal_drawn(0xDEC1, (tokens, width), (experts, width, inner), (experts, width, inner),
                               (experts, inner, width), dtype=jnp.bfloat16)(0)
    choice = np.random.default_rng(5)
    indices = jnp.asarray(np.stack([choice.permutation(experts)[:2] for _ in range(tokens)]), jnp.int32)
    routed = jnp.asarray(choice.dirichlet(np.ones(2), tokens), jnp.float32)
    banks = {name: {'kernel': formats.NvFp4.quantized(kernel)}
             for name, kernel in zip(('gate_proj', 'up_proj', 'down_proj'), kernels, strict=True)}

    def out(precision):
        layer = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width,
                          input_format='nvfp4', activation=Situ(GATE_CAP, UP_CAP), dtype=jnp.bfloat16,
                          precision=precision)
        with nn.logical_axis_rules(DEFAULT_RULES):
            return np.asarray(layer.apply({QUANTIZATION: banks}, x, routed, indices), np.float32)

    assert_rows_near(out(jax.lax.DotAlgorithmPreset.F32_F32_F32), out(None), 'declared rows', scaled=2.0**-6)


@pytest.mark.parametrize('form, target', [('fp8_128', 'sm103'), ('mxfp8', 'sm103'), ('nvfp4', 'sm90')])
def test_an_expert_layer_that_names_xla_runs_no_launch_over_its_packed_banks(form, target):
    """`implementation='xla'` names every product of an expert layer, whichever choice decides its banks'
    format: each of the three is XLA's, where the layer left to its selectors launches over the codes."""
    experts, width, inner, tokens, shape = 8, 1024, 2048, 16, jax.ShapeDtypeStruct

    def bank(depth, out):
        if form == 'nvfp4':
            return jax.eval_shape(formats.NvFp4.of, shape((experts, depth, out), jnp.uint8),
                                  shape((experts, depth // 16, out), jnp.float8_e4m3fn),
                                  shape((experts,), jnp.float32))
        codes = shape((experts, out, depth), jnp.float8_e4m3fn)
        if form == 'mxfp8':
            return formats.MxFp8Bank(codes, shape((experts, out, depth // 32), jnp.float8_e8m0fnu))
        return formats.Fp8Bank(codes, shape((experts, depth // 128, out), jnp.float32))

    banks = {name: {'kernel': bank(*sides)} for name, sides in (
        ('gate_proj', (width, inner)), ('up_proj', (width, inner)), ('down_proj', (inner, width)))}

    def kernels(implementation):
        layer = ExpertMLP(num_experts=experts, hidden_features=inner, out_features=width, dtype=jnp.bfloat16,
                          input_format=form if form == 'fp8_128' else None, implementation=implementation)
        with (generation.assumed(target), nn.logical_axis_rules(DEFAULT_RULES),
              generation.routes() as routes):
            jax.make_jaxpr(lambda banks, *call: layer.apply({QUANTIZATION: banks}, *call))(
                banks, shape((tokens, width), jnp.bfloat16), shape((tokens, 2), jnp.float32),
                shape((tokens, 2), jnp.int32))
        return {route.kernel for route in routes if route.choice in EXPERT_PRODUCTS}

    assert kernels('xla') == {'xla'}
    assert 'xla' not in kernels('auto')


def _next_in_fp8(directory):
    """Qwen3-Next's release stored as Qwen3-Coder-Next-FP8 stores its: every projection in FP8 blocks but
    those that release's config leaves, its delta nets' queries, keys, values and gates one fused weight."""
    shutil.copytree(FIXTURES.parent / 'hf/qwen3-next-tiny', directory)
    stated = json.loads((FIXTURES.parent / 'hf/qwen3-coder-next-fp8/config.json').read_text())
    config = json.loads((directory / 'config.json').read_text())
    config['quantization_config'] = stated['quantization_config']
    (directory / 'config.json').write_text(json.dumps(config))
    weights = directory / 'model.safetensors'
    tensors = load_file(weights)
    kept = ('.gate.', '.shared_expert_gate.', '.in_proj_ba.', 'embed_tokens', 'lm_head')
    converted = [name for name, tensor in tensors.items() if tensor.ndim == 2 and name.endswith('.weight')
                 and not any(part in name for part in kept)]
    save_file(encoded_form(codecs.fp8_blocks(), tensors, converted), weights)
    return directory


@attending('reference')
@pytest.mark.parametrize('source', ['minimax-m2', 'qwen3-next'])
def test_an_fp8_release_serves_its_weights_as_its_own_codes(source, tmp_path):
    """Loaded with `packed_weights`, every weight an FP8 release stores quantized is held as its stored codes,
    one it stores fused as each Linear's own columns of them, and computes on par with the release decoded,
    its inputs rounded alike (check 1); it writes every stored byte back. Loaded on its weights alone, where
    no product reads FP8 rows, it packs none."""
    directory = (FIXTURES.parent / 'hf/minimax-m2-fp8-tiny' if source == 'minimax-m2'
                 else _next_in_fp8(tmp_path / 'source'))
    stored = load_shards(directory)
    packed, dense, whole = (Pretrained.load(directory, dtype=dtype, packed_weights=held) for dtype, held in (
        ('bfloat16', True), ('bfloat16', False), ('float32', False)))
    # The codes times their fp32 scales, no bf16 copy of them, in a model that computes in float64.
    truth = float64_twin(whole.model), widened(whole.variables)
    held = [leaf for leaf in jax.tree.leaves(packed.variables[QUANTIZATION], is_leaf=lambda leaf: isinstance(
        leaf, formats.Fp8Bank)) if isinstance(leaf, formats.Fp8Bank)]
    assert sum(bank.codes.size for bank in held) == sum(
        tensor.size for name, tensor in stored.items() if name + '_scale_inv' in stored) > 0

    def scores(model, variables):
        return jax.jit(lambda ids: model.apply(variables, ids))

    assert_as_exact(scores(packed.model, packed.variables), scores(dense.model, dense.variables),
                    token_draw(0xF8C3, dense.model.vocab_size, (2, 11)),
                    'an FP8 release served as its codes', seeds=16, truth_fn=scores(*truth))
    packed.save(tmp_path / 'packed')
    written = load_shards(tmp_path / 'packed')
    assert set(written) == set(stored)
    for name, tensor in stored.items():
        np.testing.assert_array_equal(np.asarray(written[name]), np.asarray(tensor), err_msg=name)
    alone = Pretrained.load(directory, dtype='bfloat16', packed_weights=True, unrounded_inputs=True)
    assert QUANTIZATION not in alone.variables


def test_coded_projection_accepts_gather_table_rows():
    """`expert_routes.gathered`, `_rows_at`, `coded_experts`, `_coded_projection`, and direct
    `fp8_bank_product` (incl. `_fp8_bank_tangent`) all accept structured `Gather` tables forward and back."""
    from dew.nn.coded_experts import _coded_projection, coded_experts, fp8_experts_product
    from dew.nn.coded_rows import CodedRows, fp8_bank_product, fp8_row_codes
    from dew.nn.expert_routes import _rows_at, gathered
    from dew.nn.kernels.grouped_rows import Gather

    rng = np.random.default_rng(0xC0DE)
    n_tok, k_slots, groups, k_dim, n_dim = 4, 2, 2, 128, 128
    tokens = jnp.asarray(rng.standard_normal((n_tok, k_dim)), jnp.bfloat16)
    scales = jnp.asarray(np.abs(rng.standard_normal((n_tok,))) + 0.1, jnp.float32)
    kernel = jnp.asarray(rng.standard_normal((groups, k_dim, n_dim)), jnp.bfloat16)
    down_k = jnp.asarray(rng.standard_normal((groups, n_dim, k_dim)), jnp.bfloat16)
    order = jnp.arange(n_tok * k_slots, dtype=jnp.int32)
    sizes = jnp.asarray([n_tok, n_tok], jnp.int32)
    gather_obj = Gather(order, slots=k_slots, in_range=True)
    plain_idx = order // k_slots
    g_table = Gathered(tokens, gather_obj, None)
    plain_table = Gathered(tokens, plain_idx, None)

    # Canonical materialization and permutation boundaries (`expert_routes.gathered` & `_rows_at`).
    np.testing.assert_array_equal(np.asarray(gathered(g_table)), np.asarray(gathered(plain_table)))
    np.testing.assert_array_equal(
        np.asarray(gathered(_rows_at(g_table, order[::-1]))),
        np.asarray(gathered(_rows_at(plain_table, order[::-1]))),
    )

    for rest in (None, jnp.asarray(rng.standard_normal((n_tok, k_dim)) * 0.1, jnp.bfloat16)):
        rounded_in = RoundedRows(tokens, 'nvfp4', jnp.bfloat16)
        rounded_in.__dict__['values'] = CodedRows(tokens, scales, rest)
        got = _coded_projection(rounded_in, g_table, kernel, 'gate_proj', group_sizes=sizes,
                                compute=jnp.bfloat16, implementation='xla', precision=None, owned=False)
        want = _coded_projection(rounded_in, plain_table, kernel, 'gate_proj', group_sizes=sizes,
                                 compute=jnp.bfloat16, implementation='xla', precision=None, owned=False)
        assert_rows_near(np.asarray(got, np.float32), np.asarray(want, np.float32),
                         f"coded_projection Gather rest={rest is not None}", scaled=1e-2)

    # Full owning `coded_experts` value + reverse through a structured `Gather` table.
    def layer_loss(toks, rows_table):
        out = coded_experts(Gathered(toks, rows_table, None), (kernel, kernel, down_k), sizes,
                            jnp.bfloat16, 'xla', None, 'swiglu', None, 'fp8_128')
        return jnp.sum(out.astype(jnp.float32))

    val_g, grad_g = jax.jit(jax.value_and_grad(lambda t: layer_loss(t, gather_obj)))(tokens)
    val_p, grad_p = jax.jit(jax.value_and_grad(lambda t: layer_loss(t, plain_idx)))(tokens)
    np.testing.assert_array_equal(np.asarray(val_g), np.asarray(val_p))
    np.testing.assert_array_equal(np.asarray(grad_g), np.asarray(grad_p))

    fp8_bank = _fp8_bank(rng, k_dim, n_dim, groups)
    # Direct `fp8_bank_product(..., table=Gather(...))` exercises `_fp8_bank_tangent` on raw `Gather`.
    got_dir, jvp_dir = jax.jvp(
        lambda t: fp8_bank_product(t, fp8_row_codes(t, 'fp8_128'), fp8_bank, sizes, table=gather_obj),
        (tokens,), (jnp.ones_like(tokens),))
    want_dir, jvp_ref = jax.jvp(
        lambda t: fp8_bank_product(t, fp8_row_codes(t, 'fp8_128'), fp8_bank, sizes, table=plain_idx),
        (tokens,), (jnp.ones_like(tokens),))
    np.testing.assert_array_equal(np.asarray(got_dir), np.asarray(want_dir))
    np.testing.assert_array_equal(np.asarray(jvp_dir), np.asarray(jvp_ref))
    got_fp8, got_jvp = jax.jvp(
        lambda t: fp8_experts_product(RoundedRows(t, 'fp8_128', jnp.bfloat16), g_table, fp8_bank,
                                      ('exp', 'embed', 'mlp'), sizes),
        (tokens,), (jnp.ones_like(tokens),))
    want_fp8, want_jvp = jax.jvp(
        lambda t: fp8_experts_product(RoundedRows(t, 'fp8_128', jnp.bfloat16), plain_table, fp8_bank,
                                      ('exp', 'embed', 'mlp'), sizes),
        (tokens,), (jnp.ones_like(tokens),))
    np.testing.assert_array_equal(np.asarray(got_fp8), np.asarray(want_fp8))
    np.testing.assert_array_equal(np.asarray(got_jvp), np.asarray(want_jvp))
