"""Products that round their input rows to the narrow format their release declares (`dew.nn.coded_rows`):
experts' (`Mixture.expert_inputs`) and Linears' (`InputQuantization`), held to vLLM's arithmetic (vllm
627372b04, models/inkling2/nvidia/ops/nvfp4.py, activation.py and moe.py, and
model_executor/layers/quantization/utils/fp8_utils.py) written out here."""

import contextlib
import dataclasses
import functools
import json
import shutil
from collections.abc import Callable

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from arm_arithmetic import widened
from contract_support import normal_drawn
from flax import linen as nn
from interop_support import token_draw
from model_support import attending, encoded_form, float64_twin
from moe_support import exchange_read
from reference_error import assert_as_exact, assert_rows_near, equations
from safetensors.numpy import load_file, save_file
from test_inkling2 import FIXTURES

from dew.interop import Pretrained, codecs
from dew.interop.decoder_parts import ExportRefused
from dew.interop.sources import load_shards
from dew.mesh import DEFAULT_RULES, mesh_axes
from dew.nn.activations import Situ
from dew.nn.coded_experts import fp8_experts_product
from dew.nn.coded_rows import RoundedRows, coded_rows, fp8_bank_product, fp8_linear_product, fp8_row_codes
from dew.nn.dense import Dense
from dew.nn.expert_parameters import EXPERT_AXES, Layered
from dew.nn.expert_routes import Gathered
from dew.nn.kernels import bits, formats, generation, mx_quantize
from dew.nn.kernels.lowered import read_operations
from dew.nn.kernels.selection import KernelRefused
from dew.nn.moe import ExpertMLP, expert_projection
from dew.nn.precision import fp32_result_dot_general
from dew.quantization import QUANTIZATION, InputQuantization, packed_values
from dew.training import MeshSpec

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


def _rows_coded(graph) -> int:
    """The launches of a traced program that code rows: an expert layer's tokens, and its hidden rows."""
    return sum(each.primitive.name == 'composite' and each.params['name'] == 'rime.block_quantize'
               for each in equations(graph))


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


@pytest.mark.mesh(devices=2)
def test_unrounded_rows_through_an_fp8_matrix_laid_for_four_compute_on_two_as_it_whole():
    """Rows no FP8 rounds (a model's unrounded down projection) through an FP8 release's experts laid for four
    devices (a snapshot of another mesh) inside a step splitting their 384 inputs over two: the matrix is laid
    for the two first (`expert_shares.laid_depth`), so each device's rows meet its planes, forward and back,
    as the experts whole compute (row 21845: four's planes met rows two laid, and the product refused)."""
    rng = np.random.default_rng(21845)
    bank = _fp8_bank(rng, 384, 256, 4)
    x = jnp.asarray(rng.standard_normal((12, 384)), jnp.float32)
    moved = jnp.asarray(rng.standard_normal((12, 256)), jnp.float32)
    sizes = jnp.asarray([5, 0, 4, 3], jnp.int32)

    def both(x, bank):
        out, pull = jax.vjp(lambda x: expert_projection(x, bank, sizes, jnp.float32, 'xla', None,
                                                        weight_axes=EXPERT_AXES['down_proj']), x)
        return out, pull(moved)[0]

    whole = jax.jit(functools.partial(both, bank=bank))(x)
    with jax.set_mesh(MeshSpec(tensor=2).build(jax.devices()[:2])), nn.logical_axis_rules(DEFAULT_RULES):
        laid = jax.jit(functools.partial(both, bank=bank.laid_over(4)))(x)
    for name, one, held in zip(('value', 'gradient'), whole, laid, strict=True):
        assert_rows_near(np.asarray(held), np.asarray(one), f'laid for four, {name}', scaled=1e-5)


@pytest.mark.mesh(devices=2)
def test_a_reload_hands_a_runs_laid_rows_to_its_read_before_unlaying_them():
    """A reload of FP8 matrices served whole from a scanned store's banks laid for two devices, each layer's
    row read only as it is read (`layer_names.StoredRow`), alone or among a run's rows still to stack: each
    row goes to the reload's read first (`engine`'s `_selected`, which cuts it where the reload's participants
    read it) and is unlaid after, reading back as the store's layers (row 21847: the rows were unlaid off
    their whole banks, over every device a snapshot lies on)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.nn.backbones.layer_names import Stacked, StoredRow
    from dew.nn.coded_rows import fp8_reloaded, laid_fp8_shares

    mesh = MeshSpec(tensor=2).build(jax.devices()[:2])
    stack = jax.tree.map(lambda plane: plane.reshape(2, 3, *plane.shape[1:]),
                         _fp8_bank(np.random.default_rng(21847), 384, 256, 6))
    split, whole = (NamedSharding(mesh, spec) for spec in (PartitionSpec(None, None, None, 'tensor'),
                                                           PartitionSpec()))
    laid = laid_fp8_shares(dataclasses.replace(stack, codes=jax.device_put(stack.codes, split),
                                               scales=jax.device_put(stack.scales, whole)))
    codes, scales = ([StoredRow(plane, (layer,)) for layer in range(2)]
                     for plane in (laid.codes, laid.scales))
    incoming = {'layer': dataclasses.replace(laid, codes=codes[0], scales=scales[0]),
                'run': dataclasses.replace(laid, codes=Stacked(tuple(codes), (2,)),
                                           scales=Stacked(tuple(scales), (2,)))}
    first = jax.tree.map(lambda plane: plane[0], stack)
    handed = []

    def read(plane):
        handed.append(plane)
        return plane.bank[plane.index] if isinstance(plane, StoredRow) else plane

    reloaded, _ = fp8_reloaded(incoming, {'layer': first, 'run': stack}, read)
    assert len(handed) == 6 and all(isinstance(plane, StoredRow) for plane in handed), handed
    jax.tree.map(np.testing.assert_array_equal, reloaded['layer'], first)
    rows = jax.tree.map(lambda plane: jnp.stack(plane.rows), reloaded['run'],
                        is_leaf=lambda plane: isinstance(plane, Stacked))
    jax.tree.map(np.testing.assert_array_equal, rows, stack)
