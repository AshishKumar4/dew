"""Query/key prologue and output-hook witnesses (`Hooks.query`, `Hooks.key`, `Hooks.output`, mixers)."""

import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import assert_as_exact, dew_path, with_gradients
from test_attention_mosaic import SEEDS, WGMMA, _device, _pinned

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.inspection import QK
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_mosaic,
    attention_mosaic_registers,
    attention_route,
)
from dew.nn.kernels.templates.hooks import NO_HOOK, Hook, Side
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import CausalSelfAttention
from dew.nn.mla import MultiHeadLatentAttention
from dew.nn.qsa import QSA
from dew.nn.rope import YarnScaling

ROWS, TOKENS, HEADS, KV_HEADS = 1, 64, 2, 1
EPSILON = 1e-6


def normed(x, positions, weight):
    del positions
    wide = x.astype(jnp.promote_types(x.dtype, jnp.float32))
    return (wide * jax.lax.rsqrt(jnp.mean(wide * wide, axis=-1, keepdims=True) + EPSILON)
            * weight).astype(x.dtype)


def rotated(x, positions, weight, frequencies):
    wide = normed(x, positions, weight).astype(jnp.promote_types(x.dtype, jnp.float32))
    half = x.shape[-1] // 2
    angles = positions.astype(wide.dtype) * frequencies[:, :half].astype(wide.dtype)
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    first, second = wide[:, :half], wide[:, half:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1).astype(x.dtype)


def weighed(x, positions, weight, frequencies):
    del frequencies
    wide = jnp.promote_types(x.dtype, jnp.float32)
    return (x.astype(wide) * weight.astype(wide) * (1.0 + positions.astype(wide) / 1024.0)
            + 0.125).astype(x.dtype)


def rounded(x, positions, weight, frequencies):
    del positions, frequencies
    return (x * weight) * weight


PROLOGUES = {"weighed": weighed, "rotated": rotated, "rounded": rounded}


def frequencies(width: int) -> np.ndarray:
    half = (10_000.0 ** (-np.arange(width // 2) / (width // 2))).astype(np.float32)
    return np.concatenate([half, half])[None, :]


def _written_out(operand: jax.Array, weight: jax.Array, frequency: jax.Array) -> jax.Array:
    wide = operand.astype(jnp.promote_types(operand.dtype, jnp.float32))
    scale = jax.lax.rsqrt(jnp.mean(wide * wide, axis=-1, keepdims=True) + EPSILON)
    normed_ = (wide * scale * weight[None, None]).astype(operand.dtype).astype(wide.dtype)
    half = operand.shape[-1] // 2
    angles = jnp.arange(operand.shape[1], dtype=wide.dtype)[None, :, None, None] * frequency[0, :half].astype(
        wide.dtype)
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    first, second = normed_[..., :half], normed_[..., half:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1).astype(
        operand.dtype)


def hooks(query_weight, key_weight, width: int, prologue=rotated) -> template.Hooks:
    frequency = Side(frequencies(width), template.Kind.WIDTH)
    return template.Hooks(query=Hook(prologue, (Side(query_weight, template.Kind.WIDTH), frequency)),
                          key=Hook(prologue, (Side(key_weight, template.Kind.WIDTH), frequency)))


def drawing(dtype, width: int, tokens: int = TOKENS):
    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 6)
        shapes = ((ROWS, tokens, HEADS, width), (ROWS, tokens, KV_HEADS, width),
                  (ROWS, tokens, KV_HEADS, width))
        operands = [jax.random.normal(stream, shape, jnp.float32).astype(dtype)
                    for stream, shape in zip(streams[:3], shapes, strict=True)]
        weights = [1.0 + 0.1 * jax.random.normal(stream, (1, width), jnp.float32) for stream in streams[3:5]]
        dout = jax.random.normal(streams[5], (ROWS, tokens, HEADS, width), jnp.float32).astype(dtype)
        return (*operands, *weights, dout)

    return draw


def qwen3_hooks(query_weight, key_weight, cos, sin, tokens: int, width: int, *,
                dtype=jnp.bfloat16) -> template.Hooks:
    from dew.nn.norms import RowNorm
    from dew.nn.rope import rotation_prologue

    norm = RowNorm(epsilon=EPSILON, dtype=jnp.dtype(dtype).name, scale_offset=False, scale_after_cast=True)
    q_hook, k_hook = (rotation_prologue(cos, sin, width, tokens, norm=norm, weight=w)
                      for w in (query_weight, key_weight))
    return template.Hooks(query=q_hook, key=k_hook)


def _qwen3_angles(tokens: int, width: int) -> tuple[jax.Array, jax.Array]:
    turned = jnp.arange(tokens, dtype=jnp.float32)[:, None] * frequencies(width)[:, :width // 2]
    return jnp.cos(turned), jnp.sin(turned)


def _angled(x, positions, weight, cos, sin):
    wide = normed(x, positions, weight).astype(jnp.promote_types(x.dtype, jnp.float32))
    half = x.shape[-1] // 2
    first, second = wide[:, :half], wide[:, half:]
    cos, sin = cos[:, :half].astype(wide.dtype), sin[:, :half].astype(wide.dtype)
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1).astype(x.dtype)


def _angles(width: int, tokens: int = TOKENS) -> tuple[Side, Side]:
    turned = np.arange(tokens, dtype=np.float32)[:, None] * frequencies(width)
    cos, sin = (jnp.asarray(f(turned))[None, :, None, :] for f in (np.cos, np.sin))
    return Side(cos, template.Kind.OUTPUT), Side(sin, template.Kind.OUTPUT)


def _gated(out, gate):
    wide = jnp.promote_types(out.dtype, jnp.float32)
    return (out.astype(wide) * jax.nn.sigmoid(gate.astype(wide))).astype(out.dtype)


@INTERPRETS
def test_mosaic_forward_and_certified_prologues_interpreted():
    """Interpreted Mosaic forward (plain + training with Qwen3 hooks, `Kind.OUTPUT` row angles, and
    `certified` key/both + fp32 refusal) matches eager reference (check 1)."""
    target = generation.gpu_target("sm90")
    spans128 = template.spans(128, 128, ROWS, causal=True)
    tiles2 = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA)
    cos128, sin128 = _qwen3_angles(128, 128)

    def ours_qwen3(q, k, v, qw, kw):
        h = qwen3_hooks(qw[0], kw[0], cos128, sin128, 128, 128)
        with _device(interpret=True, target=target), _pinned(tiles2):
            return {"plain": attention_mosaic.forward(q, k, v, spans128, h, residuals=template.Kept.NONE,
                                                      interpret=True),
                    "training": attention_mosaic.forward(q, k, v, spans128, h, residuals=template.Kept.SPLIT,
                                                         interpret=True)[0]}

    def ref_qwen3(q, k, v, qw, kw):
        h = qwen3_hooks(qw[0], kw[0], cos128, sin128, 128, 128, dtype=q.dtype)
        ref = template.reference(q, k, v, spans128, h)
        return {"plain": ref, "training": ref}

    assert_as_exact(jax.jit(ours_qwen3), jax.jit(ref_qwen3), lambda s: drawing(jnp.bfloat16, 128, 128)(s)[:5],
                    "mosaic plain+training forward qwen3 128", seeds=SEEDS)

    width = 64
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)
    cos, sin = _angles(width)
    tiles1 = attention_mosaic.Tiles(64, 64, 2, 1, family=WGMMA)

    def variants(qw, kw):
        both = hooks(qw, kw, width, weighed)
        angled = template.Hooks(query=Hook(_angled, (Side(qw, template.Kind.WIDTH), cos, sin)))
        return {"angled": angled, "cert_key": dataclasses.replace(both, query=NO_HOOK), "cert_both": both}

    def ours_small(q, k, v, qw, kw):
        choices = variants(qw, kw)
        with _device(interpret=True, target=target):
            with _pinned(tiles1):
                result = {"angled": attention_mosaic.forward(q, k, v, spans, choices.pop("angled"),
                                                             interpret=True)}
            with jax.default_matmul_precision("default"):
                for name, h in choices.items():
                    _, (result[name], *_) = attention_mosaic.certified(q, k, v, spans, h, interpret=True)
        return result

    def ref_small(q, k, v, qw, kw):
        return {name: template.reference(q, k, v, spans, h) for name, h in variants(qw, kw).items()}

    assert_as_exact(jax.jit(ours_small), jax.jit(ref_small), lambda s: drawing(jnp.bfloat16, width)(s)[:5],
                    "mosaic angled and certified prologues", seeds=SEEDS)

    q32, k32, v32, qw32, kw32 = drawing(jnp.float32, width)(0)[:5]
    with (generation.assumed("sm90"), jax.default_matmul_precision("default"),
          pytest.raises(NotImplementedError)):
        attention_mosaic.certified(q32, k32, v32, spans, hooks(qw32, kw32, width, weighed), interpret=True)


def test_a_tpus_forward_takes_a_normed_rotation_query_prologue_in_its_launch():
    """A v5e's 16-bit width-128 forward under Qwen3's query prologue (its heads normed, then turned): its
    MXU family holds no register layout, so the prologue forms in its own (`Issuer.prologue_home`, none
    named) and its launch takes it, as a GPU's does."""
    tokens, width = 256, 128
    spans = template.spans(tokens, tokens, ROWS, causal=True)
    cos, sin = _qwen3_angles(tokens, width)
    held = []

    def bound(query, key, weight):
        hooks = template.Hooks(query=qwen3_hooks(weight, weight, cos, sin, tokens, width).query)
        op, _ = attention_mosaic.bind_forward(query, key, key, spans, hooks, scale=None,
                                              natural=attention_mosaic.NATURAL, residuals=template.Kept.NONE,
                                              in_key=False)
        held.append(op.query_mod is not None)
        return query

    with generation.assumed("v5e"):
        jax.eval_shape(bound, jax.ShapeDtypeStruct((ROWS, tokens, HEADS, width), jnp.bfloat16),
                       jax.ShapeDtypeStruct((ROWS, tokens, KV_HEADS, width), jnp.bfloat16),
                       jax.ShapeDtypeStruct((width,), jnp.float32))
    assert held == [True]


def test_public_attention_prologues_and_output_hooks_match_reference():
    """`scaled_dot_product_attention` under row-angled prologues and output gates matches plain JAX across
    template, reference, and xla routes (check 1)."""
    width = 32
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)
    cos, sin = _angles(width)
    routes = ("template", "reference", "xla")
    freq = frequencies(width)

    def run_all(q, k, v, qw, kw, gate, do):
        def angled(weight):
            return Hook(_angled, (Side(weight, template.Kind.WIDTH), cos, sin))

        def run(impl):
            def pro(q, k, v, qw, kw):
                return scaled_dot_product_attention(q, k, v, causal=True, implementation=impl,
                                                    query_prologue=angled(qw), key_prologue=angled(kw))

            def gated(q, k, v, g):
                hook = Hook(_gated, (Side(g, template.Kind.OUTPUT),))
                return scaled_dot_product_attention(q, k, v, causal=True, implementation=impl,
                                                    output_hook=hook)

            return with_gradients(pro)(q, k, v, qw, kw, do), with_gradients(gated)(q, k, v, gate, do)
        return {impl: run(impl) for impl in routes}

    ref_p = with_gradients(lambda q, k, v, qw, kw: template.reference(
        _written_out(q, qw, freq), _written_out(k, kw, freq), v, spans))
    ref_g = with_gradients(lambda q, k, v, g: _gated(template.reference(q, k, v, spans), g))

    def run_ref(q, k, v, qw, kw, gate, do):
        return dict.fromkeys(routes, (ref_p(q, k, v, qw, kw, do), ref_g(q, k, v, gate, do)))

    def draw(seed):
        q, k, v, qw, kw, dq = drawing(jnp.float32, width)(seed)
        gate = jax.random.normal(jax.random.key(seed + 1000), q.shape, jnp.float32)
        return q, k, v, qw, kw, gate, dq

    assert_as_exact(jax.jit(run_all), jax.jit(run_ref), draw, "public prologued+gated routes", seeds=SEEDS)


def _rotated_shifted(x, positions, weight, freqs):
    return rotated(x, positions + np.int32(100_000), weight, freqs)


@INTERPRETS
def test_trigonometric_prologues_in_kernel_and_signed_zero_interpreted():
    """Rows 15337/15338: in-kernel Cody-Waite trig training (fast+accurate) and `-0.0` preservation on
    `sin`/`tan` match eager reference interpreted (check 1)."""
    width, half, quarter = 128, 64, 32
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)
    target = generation.gpu_target("sm90")
    def ours_train(q, k, v, qw, kw, dout):
        h = hooks(qw, kw, width, _rotated_shifted)
        trained = {}
        with _device(interpret=True, target=target):
            for name in attention_route.FORMS:
                acc = name == "accurate"
                op, bound = attention_mosaic.bind_forward(
                    q, k, v, spans, h, scale=None, natural=acc, residuals=template.Kept.SPLIT,
                    interpret=True, in_key=False)
                assert op.query_mod is not None and op.query_trig
                out, *saved = op.run_bound(bound)
                grads = attention_mosaic.backward(q, k, v, spans, h, dout, residuals=tuple(saved),
                                                  natural=acc, accurate=acc, interpret=True)
                dq, q_hook = attention_route._pulled(q, h.query, grads.query)
                dk, k_hook = attention_route._pulled(k, h.key, grads.key)
                trained[name] = (out, dq, dk, grads.value, q_hook.sides[0].value, k_hook.sides[0].value)
        return trained

    ref_train = with_gradients(lambda q, k, v, qw, kw: template.reference(
        q, k, v, spans, hooks(qw, kw, width, _rotated_shifted)))
    assert_as_exact(jax.jit(ours_train),
                    jax.jit(lambda *xs: dict.fromkeys(attention_route.FORMS, ref_train(*xs))),
                    drawing(jnp.bfloat16, width), "mosaic split trig training fast+accurate", seeds=SEEDS)

    full = template.spans(TOKENS, TOKENS, ROWS, causal=False)
    side_vals = np.concatenate([np.full((1, quarter), -0.0, np.float32),
                                np.full((1, width - quarter), 0.0, np.float32)], axis=-1)

    def signed_zero_trig(x, positions, side):
        wide = jnp.promote_types(x.dtype, jnp.float32)
        phase = positions.astype(jnp.float32) * side[:, :half].astype(jnp.float32)
        delta = jnp.where(jnp.signbit(jnp.sin(phase)) & jnp.signbit(jnp.tan(phase)),
                          np.float32(0.5), np.float32(-0.5)).astype(wide)
        return jnp.concatenate([(x[:, :half].astype(wide) + delta).astype(x.dtype), x[:, half:]], axis=-1)

    h_zero = template.Hooks(query=Hook(signed_zero_trig, (Side(side_vals, template.Kind.WIDTH),)))
    k_pos = jnp.concatenate([jnp.ones((quarter,), jnp.bfloat16), -jnp.ones((quarter,), jnp.bfloat16),
                             jnp.zeros((half,), jnp.bfloat16)])
    k_base = jnp.broadcast_to(
        jnp.where((jnp.arange(TOKENS) % 2 == 0)[:, None], k_pos, -k_pos)[None, :, None, :],
        (ROWS, TOKENS, KV_HEADS, width))
    v_sign = jnp.where((jnp.arange(TOKENS) % 2 == 0)[:, None], jnp.ones((width,), jnp.bfloat16),
                       -jnp.ones((width,), jnp.bfloat16))[None, :, None, :]

    def draw_z(seed):
        qr, kr, vr = drawing(jnp.bfloat16, width)(seed)[:3]
        return ((np.float32(0.05) * qr.astype(jnp.float32)).astype(jnp.bfloat16),
                (k_base.astype(jnp.float32) + np.float32(0.05) * kr.astype(jnp.float32)).astype(
                    jnp.bfloat16),
                (v_sign.astype(jnp.float32) + np.float32(0.1) * vr.astype(jnp.float32)).astype(jnp.bfloat16))

    def ours_z(q, k, v):
        with _device(interpret=True, target=target):
            op, bound = attention_mosaic.bind_forward(q, k, v, full, h_zero, scale=None, natural=True,
                                                      residuals=template.Kept.NONE, interpret=True,
                                                      in_key=False)
            assert op.query_mod is not None and op.query_trig
            return op.run_bound(bound)

    assert_as_exact(jax.jit(ours_z), jax.jit(lambda q, k, v: template.reference(q, k, v, full, h_zero)),
                    draw_z, "mosaic forward signed zero trig", seeds=SEEDS)


def test_a_long_contexts_host_positions_bound_its_trig_prologue():
    """A query prologue's host side of 8192 positions, a long context's rotary places, bounds at its least and
    greatest, widened to zero (`host_param_bounds`), so the trig proof reads them where it read none past
    4096 entries."""
    from dew.nn.kernels.templates import attention_mosaic_trig

    side = Side(np.arange(8192, dtype=np.int32).reshape(1, 1, 8192) + 1, template.Kind.QUERY)
    assert attention_mosaic_trig.host_param_bounds((template.Kind.QUERY,), (side,)) == ((0.0, 8192.0),)


def test_trigonometric_prologue_domain_proof_and_host_bounds():
    """Row 15338: trig fusion declines unproved/out-of-range/device/traced/non-real ops and proves every
    launch geometry without retaining tracers in `_STAGED_PROLOGUES`."""
    from jax.core import Tracer

    width = 128
    spans = template.spans(TOKENS, TOKENS, ROWS, causal=True)
    q = jnp.ones((ROWS, TOKENS, HEADS, width), jnp.bfloat16)
    k = jnp.ones((ROWS, TOKENS, KV_HEADS, width), jnp.bfloat16)
    w = jnp.ones((1, width), jnp.float32)

    def huge_recip(x, pos, _w, freqs):
        return (x.astype(jnp.float32) + 1.0 / jnp.sin((pos + np.int32(1 << 30)).astype(jnp.float32)
                                                      * freqs.astype(jnp.float32))).astype(x.dtype)

    def shape_branch(x, pos, freqs):
        shift = np.int32(0 if x.shape[0] == 64 else (1 << 30))
        angles = (pos + shift).astype(jnp.float32) * freqs[:, :width // 2].astype(jnp.float32)
        return jnp.concatenate([(x[:, :width // 2].astype(jnp.float32) + jnp.sin(angles)).astype(x.dtype),
                                x[:, width // 2:]], axis=-1)

    branch_h = template.Hooks(query=Hook(shape_branch, (Side(frequencies(width), template.Kind.WIDTH),)))
    with generation.assumed("sm90"):
        for kept in (template.Kept.NONE, template.Kept.SPLIT):
            op, _ = attention_mosaic._forward_call(q, k, k, spans, hooks(w, w, width, _rotated_shifted),
                                                   scale=None, natural=attention_mosaic.NATURAL,
                                                   residuals=kept)
            assert op.query_mod is not None and op.query_trig
        h_huge = hooks(w, w, width, huge_recip)
        op_h, args_h = attention_mosaic._forward_call(q, k, k, spans, h_huge, scale=None,
                                                      natural=attention_mosaic.NATURAL)
        assert op_h.query_mod is None and bool(jnp.all(jnp.isfinite(args_h[0])))
        np.testing.assert_array_equal(np.asarray(args_h[0]),
                                      np.asarray(template.prologued(q, huge_recip, h_huge.query.sides)))
        unproved = (
            lambda x, p: jnp.sin(x.astype(jnp.float32)).astype(x.dtype),
            lambda x, p: (x.astype(jnp.float32) + jnp.sin(
                jax.lax.iota(jnp.float32, x.shape[0])[:, None])).astype(x.dtype),
            lambda x, p: (x.astype(jnp.float32) + jnp.sin(
                (p.astype(jnp.float32) + 1j).astype(jnp.complex64)).real).astype(x.dtype),
        )
        for fn in unproved:
            assert attention_mosaic._forward_call(q, k, k, spans, template.Hooks(query=Hook(fn)), scale=None,
                                                  natural=attention_mosaic.NATURAL)[0].query_mod is None
        with jax.enable_x64(new_val=True):
            assert attention_mosaic._forward_call(
                q, k, k, spans, template.Hooks(query=Hook(lambda x, p: (
                    x.astype(jnp.float32) + jnp.sin(p.astype(jnp.float64)).astype(jnp.float32)
                ).astype(x.dtype))),
                scale=None, natural=attention_mosaic.NATURAL)[0].query_mod is None
        dev_h = template.Hooks(query=Hook(rotated, (Side(w, template.Kind.WIDTH),
                                                    Side(jnp.asarray(frequencies(width)),
                                                         template.Kind.WIDTH))))
        assert attention_mosaic._forward_call(q, k, k, spans, dev_h, scale=None,
                                              natural=attention_mosaic.NATURAL)[0].query_mod is None
        op_64, _ = attention_mosaic._forward_call(q, k, k, spans, branch_h, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        assert op_64.query_mod is not None and op_64.query_trig
        traced_ops = []

        class _Box:
            def __init__(self, value):
                self.value = value

        @jax.jit
        def with_traced(freq, bias):
            box = _Box(bias)
            attention_mosaic_registers.staged_prologue_for(
                64, width, q.dtype,
                lambda x, p, held=box: (x.astype(jnp.float32) + held.value).astype(x.dtype),
                (), (), (), rewrite_trig=False)
            h = template.Hooks(query=Hook(rotated, (Side(w, template.Kind.WIDTH),
                                                    Side(freq, template.Kind.WIDTH))))
            traced_ops.append(attention_mosaic._forward_call(q, k, k, spans, h, scale=None,
                                                             natural=attention_mosaic.NATURAL)[0])
            return freq

        with_traced(jnp.asarray(frequencies(width)), jnp.float32(0.5))
        assert traced_ops[0].query_mod is None

    q_s = jnp.ones((ROWS, 32, HEADS, width), jnp.bfloat16)
    k_s = jnp.ones((ROWS, 32, KV_HEADS, width), jnp.bfloat16)
    sp_s = template.spans(32, 32, ROWS, causal=True)
    with generation.assumed("sm80"):
        p_op, p_args = attention_mosaic._forward_call(q_s, k_s, k_s, sp_s, None, scale=None,
                                                      natural=attention_mosaic.NATURAL)
        cfg = p_op.taken(p_op.bind(*p_args, residuals=template.Kept.NONE, interpret=False))
        assert isinstance(cfg, attention_mosaic.Tiles) and cfg.block_q != 64
        assert attention_mosaic._forward_call(q_s, k_s, k_s, sp_s, branch_h, scale=None,
                                              natural=attention_mosaic.NATURAL)[0].query_mod is None
    for held in attention_mosaic_registers._STAGED_PROLOGUES.values():
        assert not any(isinstance(const, Tracer) for const in held[0][0].consts)


def _mixer_ctx(**fields) -> MixerContext:
    return MixerContext(emb_features=128, num_heads=4, num_kv_heads=2, head_dim=32, max_seq_len=TOKENS,
                        dtype=jnp.bfloat16, **fields)


MIXER_LAYERS = {
    "qwen3": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_after_cast=True)),
    "gemma": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_offset=True,
                                                    attention_scale=24.0 ** -0.5, rope_theta=1e6)),
    "qwen3.5": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_offset=True, output_gate=True,
                                                      partial_rotary_factor=0.25,
                                                      partial_rotary_type="default")),
    # Two of 64 tokens' eight 8-key windows a query, its indexer's heads narrower than the layer's.
    "qsa": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, partial_rotary_factor=0.25,
                                                  partial_rotary_type="default"), qsa=QSA(2, 16, 16, 8)),
    "latent": lambda: MultiHeadLatentAttention(
        emb_features=128, num_heads=4, max_seq_len=TOKENS, q_lora_rank=48, kv_lora_rank=32,
        qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32, rope_theta=10000.0, rope_interleave=False,
        rope_scaling=YarnScaling(factor=40.0, original_max_position_embeddings=16, mscale=1.0,
                                 mscale_all_dim=1.0),
        norm_eps=1e-6, attention_bias=False, dtype=jnp.bfloat16),
}


@pytest.mark.parametrize("family", MIXER_LAYERS)
def test_a_prologued_mixer_call_is_on_par_with_its_heads_taken_before_it(family):
    """Prologued Qwen3/Gemma/Qwen3.5/QSA/MLA mixers match eager pre-attention norm+RoPE, template and xla."""
    layer = MIXER_LAYERS[family]()
    x = jnp.zeros((2, TOKENS, 128), jnp.bfloat16)
    params = nn.unbox(layer.init(jax.random.key(0), x))
    leaves, tree = jax.tree.flatten(params)
    params = tree.unflatten([leaf + 0.1 * jax.random.normal(k, leaf.shape, leaf.dtype)
                             for leaf, k in zip(leaves, jax.random.split(jax.random.key(1), len(leaves)),
                                                strict=True)])
    def probed(p, inp):
        return layer.apply(p, inp, mutable=[QK])[0]
    routes = ("template", "xla")

    def run_all(fn):
        grad_fn = with_gradients(fn)

        def call(*xs):
            out = {}
            for impl in routes:
                with generation.chosen(attention=impl):
                    out[impl] = grad_fn(*xs)
            return out

        return call

    wide = layer.clone(dtype=jnp.float64) if family == "latent" else layer.clone(
        ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    truth = with_gradients(lambda p, inp: wide.apply(p, inp, mutable=[QK])[0])
    assert_as_exact(
        run_all(layer.apply), dew_path(run_all(probed)),
        lambda s: (params, *(jax.random.normal(k, (2, TOKENS, 128)).astype(jnp.bfloat16)
                             for k in jax.random.split(jax.random.key(s)))),
        f"prologued {family} template and xla", seeds=SEEDS,
        truth_fn=lambda *xs: dict.fromkeys(routes, truth(*xs)))


def test_a_qsa_layers_attention_launch_turns_its_heads():
    """A QSA layer leaves its heads' rotation, a quarter of each turned, to its attention's prologues as any
    layer's (`_defers`): lowered for an H100, its attention's forward launch takes the turn's angles
    (`rope.rotation_prologue`'s sides, `[1, T, 1, P]`), where XLA's program would write each turned head out
    before it."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    layer = MIXER_LAYERS["qsa"]()
    layer = layer.clone(ctx=dataclasses.replace(layer.ctx, head_dim=64))
    x = jax.ShapeDtypeStruct((2, TOKENS, 128), jnp.bfloat16)
    params = jax.eval_shape(lambda: nn.unbox(layer.init(jax.random.key(0), jnp.zeros(x.shape, x.dtype))))

    def forward(p, inp):
        with generation.chosen(attention="template"):
            return layer.apply(p, inp)

    launches = [call.signature[0] for call in kernel_calls(lowered_for(forward, (params, x), "sm90"))
                if call.name == "attention_forward"]
    angles = [[shape for shape, kind in signature if kind == "f32" and shape[:3] == (1, TOKENS, 1)]
              for signature in launches]
    assert launches and all(len(each) == 2 for each in angles), launches


def test_a_declared_gate_rides_the_templates_launch_where_no_derivative_is_taken():
    """A gate declared entrywise (`attention_route.epilogue_hook`, as a model's is) on the template's route is
    the template's own output hook in a call no derivative is taken of: the call's output is the route's
    given the gate (`Hooks.output`: its fp32 output gated, rounded once), and a differentiated call's
    gradients are those of the gate applied past the call, training's form unchanged."""
    gate = attention_route.epilogue_hook(lambda out, g: out * jax.nn.sigmoid(g).astype(out.dtype))
    draws = jax.random.split(jax.random.key(3), 5)
    q, g = (jax.random.normal(draw, (1, 128, 4, 32), jnp.bfloat16) for draw in draws[:2])
    k, v = (jax.random.normal(draw, (1, 128, 2, 32), jnp.bfloat16) for draw in draws[2:4])
    cotangent = jax.random.normal(draws[4], (1, 128, 4, 32), jnp.float32)
    spans = template.spans(128, 128, 1, causal=True)

    def hooked(q, k, v, g):
        with generation.chosen(attention="template"):
            return scaled_dot_product_attention(q, k, v, causal=True,
                                                output_hook=Hook(gate, (Side(g, template.Kind.OUTPUT),)))

    def routed(q, k, v, g):
        return attention_route.attend(q, k, v, spans,
                                      template.Hooks(output=Hook(gate, (Side(g, template.Kind.OUTPUT),))))

    def past(q, k, v, g):
        with generation.chosen(attention="template"):
            out = scaled_dot_product_attention(q, k, v, causal=True)
        return template.output_hooked_rows(out, gate, (Side(g, template.Kind.OUTPUT),))

    def gradients(fn):
        def loss(*operands):
            return jnp.sum(fn(*operands).astype(jnp.float32) * cotangent)
        return jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(q, k, v, g)

    assert jnp.array_equal(jax.jit(hooked)(q, k, v, g), jax.jit(routed)(q, k, v, g))
    for mine, theirs in zip(gradients(hooked), gradients(past), strict=True):
        assert jnp.array_equal(mine, theirs)


def test_a_gated_mixers_inference_on_the_template_is_on_par_with_its_float64_self():
    """An output-gated mixer (Qwen3.5's, its heads' norm and rotation deferred into the template) whose gate
    rides the template's launch in a call no derivative is taken of holds Check 1 against the same layer in
    float64, beside the xla route's gate past the call."""
    layer = MIXER_LAYERS["qwen3.5"]()
    params = nn.unbox(layer.init(jax.random.key(0), jnp.zeros((2, TOKENS, 128), jnp.bfloat16)))

    def applied(route: str):
        def run(p, inp):
            with generation.chosen(attention=route):
                return layer.apply(p, inp)
        return run

    wide = layer.clone(ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    assert_as_exact(
        applied("template"), dew_path(applied("xla")),
        lambda s: (params, jax.random.normal(jax.random.key(s), (2, TOKENS, 128)).astype(jnp.bfloat16)),
        "a gated mixer's inference on the template", seeds=SEEDS, truth_fn=wide.apply)


def test_an_undeclared_output_hook_takes_a_grouped_decode_steps_output_as_its_call_returns_it():
    """An output hook no one declared entrywise (`attention_route.epilogue_hook`) takes a grouped decode
    step's output in the call's own layout, every route's: a hook over its rows, which the step's grouping of
    four query heads into two key heads' rows would mix, is the hook applied past the call."""
    def across_rows(out):
        return out - jnp.mean(out, axis=0, keepdims=True)

    q = jax.random.normal(jax.random.key(0), (2, 1, 4, 32), jnp.bfloat16)
    k, v = (jax.random.normal(jax.random.key(n), (2, 64, 2, 32), jnp.bfloat16) for n in (1, 2))
    lengths = jnp.asarray([40, 64], jnp.int32)
    for route in ("template", "xla"):
        with generation.chosen(attention=route):
            hooked = scaled_dot_product_attention(q, k, v, key_value_seq_lengths=lengths,
                                                  output_hook=Hook(across_rows))
            plain = scaled_dot_product_attention(q, k, v, key_value_seq_lengths=lengths)
        assert jnp.array_equal(hooked, template.output_hooked_rows(plain, across_rows, ())), route


def test_prologue_routing_wide_norm_and_dead_value_pruning():
    """Rows 15217, 15225, 15494, 15336: fp64 norm scales run eager without overflow; H100 width-128 and A100
    width-64 training forwards fuse Qwen3's prologue, ignoring discarded narrow temps; width-256 falls back to
    eager norm kernels."""
    from jax.sharding import Mesh

    from dew.nn.kernels.lowered import custom_calls
    from dew.nn.norms import RowNorm
    from dew.nn.programs import equations, opaque
    from dew.nn.rope import rotation_prologue

    layer32 = CausalSelfAttention(dataclasses.replace(_mixer_ctx(norm_eps=1e-6, scale_after_cast=True),
                                                      dtype=jnp.float32))
    with jax.enable_x64(new_val=True):
        x = jax.random.normal(jax.random.key(0), (2, TOKENS, 128), jnp.float32)
        params = nn.unbox(layer32.init(jax.random.key(1), x))
        proj = params["params"]["q_proj"]["kernel"]
        params["params"]["q_proj"]["kernel"] = jnp.where(
            jnp.arange(proj.shape[-1]) % layer32.ctx.head_dim == 0, proj * 2.0 ** -30, proj)
        sc = params["params"]["q_norm"]["scale"]
        params["params"]["q_norm"]["scale"] = jnp.where(jnp.arange(sc.shape[0]) == 0, 2.0 ** 130, 1.0).astype(
            jnp.float64)
        for impl in ("template", "xla"):
            with generation.chosen(attention=impl):
                deferred, eager = layer32.apply(params, x), layer32.apply(params, x, mutable=[QK])[0]
            assert bool(jnp.all(jnp.isfinite(eager)))
            np.testing.assert_array_equal(np.asarray(deferred), np.asarray(eager))

    tokens, width = 256, 128
    held = []
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")

    def call(q, k, v, qw, kw, cos, sin):
        norm = RowNorm(epsilon=1e-6, dtype="bfloat16", scale_offset=False, scale_after_cast=True)
        qh, kh = (rotation_prologue(cos, sin, width, tokens, norm=norm, weight=w) for w in (qw, kw))
        sp = dataclasses.replace(template.spans(tokens, tokens, 1, causal=True), excluded=True)
        held.append(attention_route.holds_prologue(q, k, v, sp, template.Hooks(query=qh, key=kh)))
        return scaled_dot_product_attention(q, k, v, causal=True, implementation="template",
                                            query_prologue=qh, key_prologue=kh)

    shapes = [((1, tokens, 4, width), jnp.bfloat16), *[((1, tokens, 2, width), jnp.bfloat16)] * 2,
              *[((width,), jnp.float32)] * 2, *[((tokens, width // 2), jnp.float32)] * 2]
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
          generation.chosen(attention_mainloop="mosaic")):
        lowered = jax.jit(call).trace(*(jax.ShapeDtypeStruct(*s) for s in shapes)).lower(
            lowering_platforms=("cuda",))
        launches = [f for f in custom_calls(lowered) if f.target == "mosaic_gpu_v2"]
        assert launches and held == [True] and any((1, width) in ln.operands for ln in launches)
        qz = jnp.zeros((1, tokens, 4, width), jnp.bfloat16)
        kz = jnp.zeros((1, tokens, 2, width), jnp.bfloat16)
        sp = template.spans(tokens, tokens, 1, causal=True)
        assert [attention_route.holds_prologue(qz, kz, kz, sp, template.Hooks(query=Hook(fn)))
                for fn in (lambda q, p: q * 2, lambda q, p: (q[:, :4] * 3, q * 2)[1])] == [True, True]
    # An A100's d64 training forward holds Qwen3's prologue too: its step compiles no more temp than eager's.
    narrow, narrow_held = 64, []

    def narrow_call(q, k, qw, kw, cos, sin):
        norm = RowNorm(epsilon=1e-6, dtype="bfloat16", scale_offset=False, scale_after_cast=True)
        qh, kh = (rotation_prologue(cos, sin, narrow, tokens, norm=norm, weight=w) for w in (qw, kw))
        spans = template.spans(tokens, tokens, 1, causal=True)
        narrow_held.append(attention_route.holds_prologue(q, k, k, spans, template.Hooks(query=qh, key=kh)))
        return q

    narrow_shapes = [((1, tokens, 4, narrow), jnp.bfloat16), ((1, tokens, 2, narrow), jnp.bfloat16),
                     *[((narrow,), jnp.float32)] * 2, *[((tokens, narrow // 2), jnp.float32)] * 2]
    with (generation.assumed("sm80"),
          jax.sharding.use_abstract_mesh(generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)),
                                                             "sm80"))):
        jax.jit(narrow_call).trace(*(jax.ShapeDtypeStruct(*s) for s in narrow_shapes))
    assert narrow_held == [True]

    layer256 = CausalSelfAttention(dataclasses.replace(_mixer_ctx(norm_eps=1e-6, scale_after_cast=True),
                                                       head_dim=256))
    x256 = jax.ShapeDtypeStruct((2, TOKENS, 128), jnp.bfloat16)
    p256 = jax.eval_shape(lambda k, inp: nn.unbox(layer256.init(k, inp)), jax.random.key(0), x256)

    def routed(fn):
        with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
              generation.chosen(attention="template"), generation.routes() as routes):
            traced = jax.make_jaxpr(fn)(p256, x256)
        return ({repr((r.choice, r.kernel)) for r in routes},
                {tuple(str(v.aval) for v in eq.invars) for eq in equations(traced.jaxpr) if opaque(eq)})

    assert routed(layer256.apply) == routed(lambda p, inp: layer256.apply(p, inp, mutable=[QK])[0])


def _run_interpreted_mosaic_rotary(q, k, v, qw, kw, dout, spans, hk, *, chip: str,
                                   pinned_bwd=None, query_only: bool = False,
                                   expect_q: bool = True, expect_k: bool = True):
    """Run the actual interpreted Mosaic backward with fused rotary store pullback (`interpret=True`) and
    assert rotary absorption directly so portable JAX fallback can never mask a bug (rows 19478, 19480)."""
    from dew.nn.kernels.templates.attention_route import (
        _backward,
        _pulled,
        pullback_without_rotation,
        rotary_pullback,
    )

    q_rot = rotary_pullback(hk.query, angles_live=False)
    k_rot = None if query_only else rotary_pullback(hk.key, angles_live=False)
    pin_ctx = (tuning.pinned({attention_mosaic.MosaicBackward: pinned_bwd})
               if pinned_bwd is not None else contextlib.nullcontext())
    with _device(interpret=True, target=generation.gpu_target(chip)), pin_ctx:
        out_fwd, peak, total, _, _ = attention_mosaic.forward(
            q, k, v, spans, hk, residuals=template.Kept.OUTPUT, natural=attention_mosaic.NATURAL,
            interpret=True)
        saved = template.OutputResiduals(out_fwd, peak, total)
        grads, absorbed = _backward(
            q, k, v, spans, hk, dout, residuals=saved, scale=None, natural=attention_mosaic.NATURAL,
            accurate=False, rounded=True, query_only=query_only, interpret=True, offset=None,
            query_rotary=q_rot, key_rotary=k_rot, return_rotary=True)
    fused_q, fused_k = absorbed
    if query_only:
        assert fused_q == expect_q and not fused_k, (chip, absorbed)
        dq = grads.query if isinstance(grads, template.Gradients) else grads
        dq, _ = pullback_without_rotation(q, hk.query, dq)
        return dq
    assert isinstance(grads, template.Gradients)
    assert (fused_q, fused_k) == (expect_q, expect_k), (chip, absorbed, (expect_q, expect_k))
    dquery, q_hook = _pulled(q, hk.query, grads.query, rotary_absorbed=fused_q)
    dkey, k_hook = _pulled(k, hk.key, grads.key, rotary_absorbed=fused_k)
    dqw = q_hook.sides[0].value.reshape(qw.shape) if len(q_hook.sides) > 2 else jnp.zeros_like(qw)
    dkw = k_hook.sides[0].value.reshape(kw.shape) if len(k_hook.sides) > 2 else jnp.zeros_like(kw)
    return (out_fwd, dquery, dkey, grads.value, dqw, dkw)


def _rotary_hooks(qw, kw, cos, sin, *, with_norm: bool, span: str, scale: float | None,
                  after: float | None, norm, dim: int, tok: int) -> template.Hooks:
    from dew.nn.rope import rotation_prologue

    return template.Hooks(
        query=rotation_prologue(cos, sin, dim, tok, norm=norm if with_norm else None,
                                weight=qw[0] if with_norm else None, span=span, scale=scale, after=after),
        key=rotation_prologue(cos, sin, dim, tok, norm=norm if with_norm else None,
                              weight=kw[0] if with_norm else None, span=span, scale=None, after=None))


def _rotary_ref_with_grads(q, k, v, qw, kw, dout, spans, cos, sin, *, with_norm: bool, span: str,
                           scale: float | None, after: float | None, norm, dim: int, tok: int):
    wide = jnp.promote_types(q.dtype, jnp.float32)

    def ref_fwd(q_, k_, v_, qw_, kw_):
        hk = _rotary_hooks(qw_, kw_, cos.astype(wide), sin.astype(wide), with_norm=with_norm, span=span,
                           scale=scale, after=after, norm=norm, dim=dim, tok=tok)
        return template.reference(q_, k_, v_, spans, hk)

    return with_gradients(ref_fwd)(q, k, v, qw, kw, dout)


def _check_staged_rotary_smem_interpreted(cos_48, sin_48, cos_32, sin_32) -> None:
    """Verify `_apply_staged_rotary` (`acc.whole is not None` SMEM path) on actual swizzled staging
    (`swizzling.staged`) for `d256` 48-pair (`0.375`) and narrow `width=32` 8-pair (`bf16` 64B swizzle,
    `unit=32 < 64`), plus `apply_paired_dq_rotary` on swizzled `(64, 64)` paired `dQᵀ` staging for both
    CTAs (`cta=0`, `cta=1`, leading 32-pair, partial 24-pair scaled, trailing 32-pair scaled)."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn.kernels.templates import attention_mosaic_scores as scores, placed, swizzling

    rows = 64
    cos_48_t, sin_48_t = cos_48[:rows], sin_48[:rows]
    cos_32_t, sin_32_t = cos_32[:rows], sin_32[:rows]

    def check_staged(width: int, count: int, cos_t, sin_t, tag: str) -> None:
        def run_smem(tile, local: int, scale: float):
            def body(inp, cos_r, sin_r, out):
                def apply(smem):
                    smem[...] = inp[...]
                    scores._apply_staged_rotary(
                        placed.PAIRED_KEYS_64, smem, cos_r, sin_r, 0, 0, rows, local, count, scale)
                    out[...] = smem[...]

                swizzling.run_scoped(apply, swizzling.staged(tile.shape, tile.dtype))

            return plgpu.kernel(
                body, out_type=jax.ShapeDtypeStruct(tile.shape, tile.dtype), grid=(1,), grid_names=("sm",),
                compiler_params=plgpu.CompilerParams(), interpret=plgpu.InterpretGPUParams(),
            )(tile, cos_t[None, :, None, :], sin_t[None, :, None, :])

        def ref_rot(tile, local: int, scale: float):
            wide = jnp.promote_types(tile.dtype, jnp.float32)
            x = tile.astype(wide)
            c, s = cos_t.astype(wide), sin_t.astype(wide)
            a, b = x[:, local:local + count], x[:, local + count:local + 2 * count]
            out = jnp.concatenate(
                [x[:, :local], a * c + b * s, b * c - a * s, x[:, local + 2 * count:]], axis=1)
            return (out * scale).astype(tile.dtype)

        def draw_tile(dtype):
            def draw(seed: int):
                return (jnp.asarray(np.random.default_rng(seed).standard_normal((rows, width)), dtype),)
            return draw

        def both_cases(fn):
            return jax.jit(lambda tile: {"lead": fn(tile, 0, 1.0),
                                         "trail_scaled": fn(tile, width - 2 * count, 0.75)})

        for dtype in (jnp.bfloat16, jnp.float32):
            assert_as_exact(both_cases(run_smem), both_cases(ref_rot), draw_tile(dtype),
                            f"{tag} ({jnp.dtype(dtype).name})", seeds=SEEDS)

    check_staged(256, 48, cos_48_t, sin_48_t, "pair64 staged SMEM partial 48-pair rotary")
    check_staged(32, 8, cos_32_t[:, :8], sin_32_t[:, :8], "narrow width=32 staged SMEM 8-pair rotary")

    def run_paired_dq(tile, start: int, count: int, scale: float, cta: int, cos_t, sin_t):
        spec = scores.RotarySpec(start=start, count=count, scale=scale)

        def body(inp, cos_r, sin_r, out):
            def apply(smem):
                smem[...] = inp[...]
                scores.apply_paired_dq_rotary(
                    placed.PAIRED_KEYS, smem, spec, (cos_r, sin_r), 0, 0, cta=cta)
                out[...] = smem[...]

            swizzling.run_scoped(apply, swizzling.staged(tile.shape, tile.dtype))

        return plgpu.kernel(
            body, out_type=jax.ShapeDtypeStruct(tile.shape, tile.dtype), grid=(1,), grid_names=("sm",),
            compiler_params=plgpu.CompilerParams(), interpret=plgpu.InterpretGPUParams(),
        )(tile, cos_t[None, :, None, :], sin_t[None, :, None, :])

    def ref_paired_dq(tile, start: int, count: int, scale: float, cta: int, cos_t, sin_t):
        wide = jnp.promote_types(tile.dtype, jnp.float32)
        x = tile.astype(wide)
        rot_cta, local = start // 64, start % 64
        if cta == rot_cta:
            c, s = cos_t.astype(wide).T, sin_t.astype(wide).T
            a, b = x[local:local + count, :], x[local + count:local + 2 * count, :]
            x = jnp.concatenate(
                [x[:local, :], a * c + b * s, b * c - a * s, x[local + 2 * count:, :]], axis=0)
        return (x * scale).astype(tile.dtype)

    def paired_cases(fn):
        return jax.jit(lambda tile: {
            "lead32_cta0": fn(tile, 0, 32, 1.0, 0, cos_32_t, sin_32_t),
            "lead32_cta1": fn(tile, 0, 32, 1.0, 1, cos_32_t, sin_32_t),
            "lead24_scaled_cta0": fn(tile, 0, 24, 0.75, 0, cos_32_t[:, :24], sin_32_t[:, :24]),
            "lead24_scaled_cta1": fn(tile, 0, 24, 0.75, 1, cos_32_t[:, :24], sin_32_t[:, :24]),
            "trail32_scaled_cta1": fn(tile, 64, 32, 0.75, 1, cos_32_t, sin_32_t),
        })

    assert_as_exact(
        paired_cases(run_paired_dq), paired_cases(ref_paired_dq),
        lambda seed: (jnp.asarray(np.random.default_rng(seed).standard_normal((64, rows)), jnp.float32),),
        "paired Blackwell fused dQ^T SMEM rotary (both CTAs)", seeds=SEEDS)


def _check_d64_and_d256_rotary_interpreted(norm_bf16) -> None:
    """Verify `sm90` fused `wgmma.fed` d64 (row 19480), `sm103` d256 partial 48-pair, `tcgen05.keys.pair64`
    staged SMEM inverse RoPE, and `sm80` `mma.sync` shared-key d256 leading half-width RoPE in interpreted
    Mosaic backward."""
    from dew.nn.rope import rotary_freqs

    tok_64, width_64 = 64, 64
    spans_64 = template.spans(tok_64, tok_64, ROWS, causal=True)
    cos_64, sin_64 = rotary_freqs(jnp.arange(tok_64), width_64, 10_000.0, dtype=jnp.float32)

    def ours_sm90_d64(q, k, v, qw, kw, dout):
        hk = _rotary_hooks(qw, kw, cos_64, sin_64, with_norm=False, span="leading", scale=None,
                           after=None, norm=norm_bf16, dim=width_64, tok=tok_64)
        return _run_interpreted_mosaic_rotary(q, k, v, qw, kw, dout, spans_64, hk, chip="sm90")

    def truth_sm90_d64(q, k, v, qw, kw, dout):
        return _rotary_ref_with_grads(q, k, v, qw, kw, dout, spans_64, cos_64, sin_64, with_norm=False,
                                      span="leading", scale=None, after=None, norm=norm_bf16,
                                      dim=width_64, tok=tok_64)

    assert_as_exact(jax.jit(ours_sm90_d64), jax.jit(truth_sm90_d64),
                    drawing(jnp.bfloat16, width_64, tok_64),
                    "sm90 fused wgmma.fed d64 rotary pullback", seeds=SEEDS)

    width_256, tok_128 = 256, 128
    spans_128 = template.spans(tok_128, tok_128, ROWS, causal=True)
    cos_32p, sin_32p = rotary_freqs(jnp.arange(tok_128), width_256, 10_000.0, rot_dim=64,
                                    partial_rotary_type="default", dtype=jnp.float32)
    cos_48, sin_48 = rotary_freqs(jnp.arange(tok_128), width_256, 10_000.0, rot_dim=96,
                                  partial_rotary_type="default", dtype=jnp.float32)
    cos_64p, sin_64p = rotary_freqs(jnp.arange(tok_128), width_256, 10_000.0, rot_dim=128,
                                    partial_rotary_type="default", dtype=jnp.float32)
    _check_staged_rotary_smem_interpreted(cos_48, sin_48, cos_32p, sin_32p)
    sm80_shared = attention_mosaic.BackwardTiles(
        64, 64, 1, 2, fused=True, shared_keys=True, family="mma.sync")

    def ours_256(q, k, v, qw, kw, dout):
        hk_32 = _rotary_hooks(qw, kw, cos_32p, sin_32p, with_norm=False, span="leading",
                              scale=None, after=None, norm=norm_bf16, dim=width_256, tok=tok_128)
        hk_48 = _rotary_hooks(qw, kw, cos_48, sin_48, with_norm=False, span="leading",
                              scale=None, after=None, norm=norm_bf16, dim=width_256, tok=tok_128)
        hk_64 = _rotary_hooks(qw, kw, cos_64p, sin_64p, with_norm=False, span="leading",
                              scale=None, after=None, norm=norm_bf16, dim=width_256, tok=tok_128)
        return {
            "sm103_d256_48": _run_interpreted_mosaic_rotary(
                q, k, v, qw, kw, dout, spans_128, hk_48, chip="sm103"),
            "sm80_shared_32": _run_interpreted_mosaic_rotary(
                q, k, v, qw, kw, dout, spans_128, hk_32, chip="sm80", pinned_bwd=sm80_shared,
                expect_q=True, expect_k=True),
            "sm80_shared_64": _run_interpreted_mosaic_rotary(
                q, k, v, qw, kw, dout, spans_128, hk_64, chip="sm80", pinned_bwd=sm80_shared,
                expect_q=False, expect_k=True),
        }

    def truth_256(q, k, v, qw, kw, dout):
        return {
            "sm103_d256_48": _rotary_ref_with_grads(
                q, k, v, qw, kw, dout, spans_128, cos_48, sin_48, with_norm=False, span="leading",
                scale=None, after=None, norm=norm_bf16, dim=width_256, tok=tok_128),
            "sm80_shared_32": _rotary_ref_with_grads(
                q, k, v, qw, kw, dout, spans_128, cos_32p, sin_32p, with_norm=False, span="leading",
                scale=None, after=None, norm=norm_bf16, dim=width_256, tok=tok_128),
            "sm80_shared_64": _rotary_ref_with_grads(
                q, k, v, qw, kw, dout, spans_128, cos_64p, sin_64p, with_norm=False, span="leading",
                scale=None, after=None, norm=norm_bf16, dim=width_256, tok=tok_128),
        }

    assert_as_exact(jax.jit(ours_256), jax.jit(truth_256), drawing(jnp.bfloat16, width_256, tok_128),
                    "sm103 partial 48-pair and sm80 shared-key d256 rotary pullback", seeds=SEEDS)


@INTERPRETS
def test_backward_rotary_pullback_fused_interpreted_matches_float64():
    """Rows 18906, 19478, 19480: actual interpreted Mosaic backward with fused inverse-RoPE + scale pullback
    (full/partial `d128` fused on `sm103`, `d64` `wgmma.fed` fused on `sm90`, `d128` norm+partial+scale,
    trailing+after, `d256` `tcgen05.keys.pair64` partial 48-pair on `sm103`, `d256` `sm80` shared-key
    leading half-width RoPE, `query_only`, and `angles_live` fallback) asserts absorption and matches eager
    float64 reference (check 1)."""
    from dew.nn.norms import RowNorm
    from dew.nn.rope import rotary_freqs

    tokens, width = 64, 128
    spans = template.spans(tokens, tokens, ROWS, causal=True)
    cos_full, sin_full = rotary_freqs(jnp.arange(tokens), width, 10_000.0, dtype=jnp.float32)
    cos_part, sin_part = rotary_freqs(jnp.arange(tokens), width, 10_000.0, rot_dim=64,
                                      partial_rotary_type="default", dtype=jnp.float32)
    cos_24, sin_24 = rotary_freqs(jnp.arange(tokens), width, 10_000.0, rot_dim=48,
                                  partial_rotary_type="default", dtype=jnp.float32)
    norm_bf16 = RowNorm(epsilon=EPSILON, dtype="bfloat16", scale_offset=False, scale_after_cast=True)

    cases = (
        ("sm103_fused_full", "sm103", cos_full, sin_full, False, "leading", None, None),
        ("sm103_norm_partial", "sm103", cos_part, sin_part, True, "leading", 0.75, None),
        ("sm103_partial_24", "sm103", cos_24, sin_24, False, "leading", None, None),
        ("sm90_trailing_after", "sm90", cos_part, sin_part, False, "trailing", None, 1.25),
    )

    def ours(q, k, v, qw, kw, dout):
        out = {}
        for name, chip, cos, sin, with_norm, span, scale, after in cases:
            hk = _rotary_hooks(qw, kw, cos, sin, with_norm=with_norm, span=span, scale=scale,
                               after=after, norm=norm_bf16, dim=width, tok=tokens)
            out[name] = _run_interpreted_mosaic_rotary(q, k, v, qw, kw, dout, spans, hk, chip=chip)
        hk_q = _rotary_hooks(qw, kw, cos_part, sin_part, with_norm=False, span="leading",
                             scale=None, after=None, norm=norm_bf16, dim=width, tok=tokens)
        out["query_only"] = _run_interpreted_mosaic_rotary(
            q, k, v, qw, kw, dout, spans, hk_q, chip="sm103", query_only=True)
        # Differentiated angles (`angles_live`) take the routed path, whose dQ, dK, dCos and dSin are held to
        # the reference alongside the fused constant-angle launches above.
        with _device(interpret=True, target=generation.gpu_target("sm103")):
            def attended_loss(q_, k_, cos_, sin_):
                hk = _rotary_hooks(qw, kw, cos_, sin_, with_norm=False, span="leading", scale=None,
                                   after=None, norm=norm_bf16, dim=width, tok=tokens)
                return jnp.sum(attention_route.attend(q_, k_, v, spans, hk).astype(jnp.float32)
                               * dout.astype(jnp.float32))

            out["angles_live"] = jax.grad(attended_loss, argnums=(0, 1, 2, 3))(q, k, cos_part, sin_part)
        return out

    def truth(q, k, v, qw, kw, dout):
        wide = jnp.promote_types(q.dtype, jnp.float32)
        ref_norm = RowNorm(epsilon=EPSILON, dtype=jnp.dtype(q.dtype).name, scale_offset=False,
                           scale_after_cast=True)
        out = {name: _rotary_ref_with_grads(
            q, k, v, qw, kw, dout, spans, cos, sin, with_norm=with_norm, span=span, scale=scale,
            after=after, norm=ref_norm, dim=width, tok=tokens)
            for name, _, cos, sin, with_norm, span, scale, after in cases}

        def ref_loss(q_, k_, cos_, sin_):
            hk = _rotary_hooks(qw, kw, cos_, sin_, with_norm=False, span="leading", scale=None,
                               after=None, norm=ref_norm, dim=width, tok=tokens)
            return jnp.sum(template.reference(q_, k_, v, spans, hk).astype(wide) * dout.astype(wide))

        cos_w, sin_w = cos_part.astype(wide), sin_part.astype(wide)
        out["query_only"] = jax.grad(ref_loss, argnums=0)(q, k, cos_w, sin_w)
        out["angles_live"] = jax.grad(ref_loss, argnums=(0, 1, 2, 3))(q, k, cos_w, sin_w)
        return out

    assert_as_exact(jax.jit(ours), jax.jit(truth), drawing(jnp.bfloat16, width, tokens),
                    "fused backward rotary pullback interpreted", seeds=SEEDS)
    _check_d64_and_d256_rotary_interpreted(norm_bf16)


def _check_rotary_compile_case(chip: str, heads: int, kv_heads: int, head_dim: int,
                               partial: float | None, pairs: int, expected: tuple[tuple[str, int], ...],
                               pinned_bwd, tokens: int) -> None:
    """Lower and compile one `CausalSelfAttention` rotary case on `chip`, asserting angle absorption and
    zero spills / zero frame."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import assembled

    layer = CausalSelfAttention(MixerContext(
        emb_features=256, num_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim, max_seq_len=tokens,
        dtype=jnp.bfloat16, qk_norm=False, partial_rotary_factor=partial, partial_rotary_type="default"))
    x = jax.ShapeDtypeStruct((1, tokens, 256), jnp.bfloat16)
    params = jax.eval_shape(
        lambda: nn.unbox(layer.init(jax.random.key(0), jnp.zeros(x.shape, x.dtype))))

    def step(p, inp):
        pin_ctx = (tuning.pinned({attention_mosaic.MosaicBackward: pinned_bwd})
                   if pinned_bwd is not None else contextlib.nullcontext())
        with generation.chosen(attention="template", attention_mainloop="mosaic"), pin_ctx:
            def loss(p_, inp_):
                out = layer.apply(p_, inp_)
                assert isinstance(out, jax.Array)
                return jnp.sum(out.astype(jnp.float32) ** 2)

            return jax.value_and_grad(loss)(p, inp)

    lowered = lowered_for(step, (params, x), chip)
    calls = kernel_calls(lowered, unrun=True)
    for prefix, expected_angles in expected:
        matched = [c for c in calls if c.name.split("__")[0].startswith(prefix)]
        assert matched, (chip, head_dim, prefix, [c.name for c in calls])
        angles = [[shape for shape, kind in c.signature[0]
                   if kind == "f32" and shape == (1, tokens, 1, pairs)]
                  for c in matched]
        assert all(len(each) == expected_angles for each in angles), (
            chip, head_dim, prefix, expected_angles, [(c.name, c.signature) for c in matched])
        if chip == "sm103" and prefix == "attention_dkv_fused" and heads == kv_heads:
            out_kinds = [kind for _, kind in matched[0].signature[1]]
            assert out_kinds.count("bf16") >= 2, (prefix, matched[0].signature)
    compiled = lowered.compile()
    attn_bins = [b for b in assembled.binaries(compiled) if b.kernel.startswith("attention_")]
    assert attn_bins, (chip, heads, kv_heads, head_dim, partial, pinned_bwd)
    if any(b.spills or b.frame for b in attn_bins):
        decoded_bins = [b for b in assembled.binaries(compiled, decoded=True, spills=True)
                        if b.kernel.startswith("attention_")]
        return (
            (chip, heads, kv_heads, head_dim, partial, pinned_bwd),
            [(b.kernel, b.registers, b.spills, b.frame, b.decreased, b.raised, b.moved)
             for b in decoded_bins],
        )
    return None


def _routed_backward_angle_tables(*, live: bool, tokens: int, width: int, heads: int) -> list[int]:
    """Lower the routed `attention_route.attend` training backward of a full-RoPE call for compile-only
    `sm103` (its Mosaic mainloop chosen), its angles differentiated (`live`) or constant, and return each
    Mosaic backward launch's count of f32 `(1, tokens, 1, pairs)` angle operands."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.rope import rotary_freqs, rotation_prologue

    spans = template.spans(tokens, tokens, ROWS, causal=True)
    cos, _ = rotary_freqs(jnp.arange(tokens), width, 10_000.0, dtype=jnp.float32)
    pairs = cos.shape[-1]

    def step(q, k, v, cos_, sin_):
        def loss(q_, k_, cos_l, sin_l):
            hk = template.Hooks(query=rotation_prologue(cos_l, sin_l, width, tokens),
                                key=rotation_prologue(cos_l, sin_l, width, tokens))
            return jnp.sum(attention_route.attend(q_, k_, v, spans, hk).astype(jnp.float32) ** 2)

        with generation.chosen(attention="template", attention_mainloop="mosaic"):
            if live:
                return jax.grad(loss, argnums=(0, 1, 2, 3))(q, k, cos_, sin_)
            return jax.grad(lambda q_, k_: loss(q_, k_, cos_, sin_), argnums=(0, 1))(q, k)

    operand = jax.ShapeDtypeStruct((ROWS, tokens, heads, width), jnp.bfloat16)
    angles = jax.ShapeDtypeStruct(cos.shape, jnp.float32)
    calls = kernel_calls(lowered_for(step, (operand, operand, operand, angles, angles), "sm103"), unrun=True)
    backward = [call for call in calls
                if call.name.split("__")[0].startswith(("attention_dq", "attention_dkv"))]
    assert backward, (live, [call.name for call in calls])
    return [sum(kind == "f32" and shape == (1, tokens, 1, pairs) for shape, kind in call.signature[0])
            for call in backward]


@COMPILES_ON_CPU
def test_sm103_backward_absorbs_rotary_pullback_with_zero_spills():
    """Rows 18906, 19480: on compile-only B300 (`sm103`), full/partial `d128` (`attention_dkv_fused`, direct
    `bf16` dK/dV), paired Blackwell fused `d128` (`tcgen05.keys.pair` on its `reader=0` rung with CTA-local
    32-pair / 24-pair `dQᵀ` RoPE), partial `d256` (`attention_dq` + `tcgen05.keys.pair64` `attention_dkv`),
    H100 (`sm90`) fused `wgmma.fed` `d64`, and `sm80` pinned `mma.sync` `d256` shared-key 32-pair (both
    dQ+dK) and 64-pair (dK) RoPE compile with zero spills."""
    tokens = 256
    pair64 = attention_mosaic.BackwardTiles(
        128, 32, 2, 1, family="tcgen05.queries", dkv_family="tcgen05.keys.pair64",
        dkv_consumers=2, dkv_blocks=(64, 64))
    pair_fused_none = attention_mosaic.BackwardTiles(
        64, 64, 2, 1, fused=True, family="mma.sync.produced", dkv_family="tcgen05.keys.pair",
        dkv_consumers=2, dkv_blocks=(64, 128), reader=0, lowered=None)
    sm80_shared = attention_mosaic.BackwardTiles(
        64, 64, 1, 2, fused=True, shared_keys=True, family="mma.sync")
    spilled = []
    for chip, heads, kv_heads, head_dim, partial, pairs, expected, pinned_bwd in (
        ("sm103", 8, 8, 128, None, 64, (("attention_dkv_fused", 4),), None),
        ("sm103", 8, 8, 128, 0.375, 24, (("attention_dkv_fused", 4),), None),
        ("sm103", 4, 2, 128, 0.5, 32, (("attention_dkv_fused", 4),), None),
        ("sm103", 4, 2, 128, 0.5, 32, (("attention_dkv_fused", 4),), pair_fused_none),
        ("sm103", 4, 2, 128, 0.375, 24, (("attention_dkv_fused", 4),), pair_fused_none),
        ("sm103", 8, 2, 256, 0.25, 32, (("attention_dq", 2), ("attention_dkv", 2)), None),
        ("sm103", 8, 2, 256, 0.375, 48, (("attention_dq", 2), ("attention_dkv", 2)), pair64),
        ("sm103", 8, 8, 256, 0.375, 48, (("attention_dq", 2), ("attention_dkv", 2)), pair64),
        ("sm90", 4, 4, 64, None, 32, (("attention_dkv_fused", 4),), None),
        ("sm80", 4, 2, 128, 0.5, 32, (("attention_dkv_shared", 4),), sm80_shared),
        ("sm80", 4, 2, 256, 0.25, 32, (("attention_dkv_shared", 4),), sm80_shared),
        ("sm80", 4, 2, 256, 0.5, 64, (("attention_dkv_shared", 2),), sm80_shared),
    ):
        found = _check_rotary_compile_case(chip, heads, kv_heads, head_dim, partial, pairs, expected,
                                           pinned_bwd, tokens)
        if found is not None:
            spilled.append(found)
    assert not spilled, "\n".join(f"{case} -> {bins}" for case, bins in spilled)
    # Differentiated angles keep the routed Mosaic backward's stores free of the inverse rotation (their dCos
    # and dSin pulled back in XLA): its launches read 4 fewer angle tables than the constant-angle call's.
    constant, live = (_routed_backward_angle_tables(live=flag, tokens=tokens, width=128, heads=8)
                      for flag in (False, True))
    assert sum(constant) - sum(live) == 4, (constant, live)
