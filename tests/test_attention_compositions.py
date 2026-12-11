"""Composed attention variants (`forgetting_attention`, `differential_attention`), Parallax subnormal scaling,
and template metamorphic properties (causal prefix equivalence and decode split-count invariance)."""

import functools

import hypothesis
import jax
import jax.numpy as jnp
import numpy as np
from attention_oracle import qkv
from generation_support import INTERPRETS
from hypothesis import strategies as st
from reference_error import assert_as_exact, with_gradients

from dew.nn import decode_geometry
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.differential_attention import differential_attention
from dew.nn.forgetting_attention import forgetting_attention
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
    attention_decode,
    attention_mosaic,
    attention_parallax,
    attention_portable,
    attention_triton,
    merged,
)
from dew.nn.kernels.templates.attention import Kept

SEEDS = 8
DIFFERENTIAL_SEEDS = 128
ROWS, LENGTH, HEADS, KV_HEADS, WIDTH = 2, 96, 4, 2, 32


def _cotangent(seed: int, shape: tuple) -> jax.Array:
    return jax.random.normal(jax.random.PRNGKey(seed + 1000), shape, jnp.bfloat16)


def _forgetting(segment_ids=None, implementation="template"):
    def ours(query, key, value, gates):
        return forgetting_attention(query, key, value, gates, segment_ids=segment_ids,
                                    implementation=implementation)

    def reference(query, key, value, gates):
        prefix = jnp.cumsum(jax.nn.log_sigmoid(gates), axis=1).transpose(0, 2, 1)
        bias = prefix[:, :, :, None] - prefix[:, :, None, :]
        return scaled_dot_product_attention(query, key, value, causal=True, bias=bias,
                                            segment_ids=segment_ids, implementation="reference")

    return ours, reference


def test_forgetting_attention_holds_check_1_against_its_logits_written_out():
    """FoX causal forgetting attention holds Check 1 (unpacked and packed) on both `template` and `auto`."""
    def draw(seed):
        query, key, value = qkv((ROWS, LENGTH, HEADS, WIDTH), jnp.bfloat16, seed=seed,
                                kv_shape=(ROWS, LENGTH, KV_HEADS, WIDTH))
        gates = jax.random.normal(jax.random.PRNGKey(seed + 500), (ROWS, LENGTH, HEADS), jnp.float32) + 2.0
        return query, key, value, gates, _cotangent(seed, (ROWS, LENGTH, HEADS, WIDTH))

    routes = ("template", "auto")
    for packed in (False, True):
        segment_ids = jnp.repeat(jnp.asarray([[1] * 40 + [2] * 56]), ROWS, axis=0) if packed else None
        arms = {route: with_gradients(_forgetting(segment_ids, route)[0]) for route in routes}
        ref = with_gradients(_forgetting(segment_ids, "template")[1])
        assert_as_exact(jax.jit(lambda *xs, arms=arms: {r: fn(*xs) for r, fn in arms.items()}),
                        jax.jit(lambda *xs, ref=ref: dict.fromkeys(routes, ref(*xs))), draw,
                        f"forgetting attention {'packed' if packed else 'one document'}", seeds=SEEDS)


def test_differential_attention_holds_check_1_against_its_two_softmaxes_written_out():
    """Differential attention holds Check 1 for output and all gradients including `lambdas`."""
    def draw(seed):
        first = qkv((ROWS, LENGTH, HEADS, WIDTH), jnp.bfloat16, seed=seed,
                    kv_shape=(ROWS, LENGTH, KV_HEADS, WIDTH))
        second = qkv((ROWS, LENGTH, HEADS, WIDTH), jnp.bfloat16, seed=seed + 100,
                     kv_shape=(ROWS, LENGTH, KV_HEADS, WIDTH))
        lambdas = jax.random.uniform(jax.random.PRNGKey(seed + 700), (HEADS,), jnp.float32, 0.1, 0.9)
        return (first[0], first[1], second[0], second[1], first[2], lambdas,
                _cotangent(seed, (ROWS, LENGTH, HEADS, WIDTH)))

    def ours(q1, k1, q2, k2, value, lambdas):
        return differential_attention((q1, q2), (k1, k2), value, lambdas)

    def reference(q1, k1, q2, k2, value, lambdas):
        first, second = (scaled_dot_product_attention(q, k, value, causal=True, implementation="reference")
                         for q, k in ((q1, k1), (q2, k2)))
        return first - lambdas[None, None, :, None].astype(second.dtype) * second

    assert_as_exact(jax.jit(with_gradients(ours)), jax.jit(with_gradients(reference)), draw,
                    "differential attention", seeds=DIFFERENTIAL_SEEDS)


def test_a_subnormal_term_decays_and_raises_before_it_rounds():
    """`attention_parallax.exp_scaled` preserves fp32 subnormal bits and saturates overflow cleanly to inf."""
    assert float(attention_parallax.exp_scaled(jnp.float32(2.0 ** -149), jnp.float32(0.0), 149)) == 1.0
    assert float(attention_parallax.exp_scaled(jnp.float32(3 * 2.0 ** -149), jnp.float32(0.0), 148)) == 1.5
    below = jax.lax.bitcast_convert_type(jnp.uint32(0x00FFFFFF), jnp.float32)
    assert float(attention_parallax.exp_scaled(below, jnp.float32(0.0), 253)) == float(
        np.finfo(np.float32).max)
    assert float(attention_parallax.exp_scaled(jnp.float32(1.0), jnp.float32(0.0), 128)) == float("inf")


_META_Q = 48
_CAUSAL_SPANS = template.spans(_META_Q, _META_Q, ROWS, causal=True)


def _dense_draw(seed: int):
    streams = jax.random.split(jax.random.key(seed), 3)
    return (jax.random.normal(streams[0], (ROWS, _META_Q, HEADS, WIDTH), jnp.bfloat16),
            *(jax.random.normal(s, (ROWS, _META_Q, KV_HEADS, WIDTH), jnp.bfloat16) for s in streams[1:]))


@jax.jit
def _causal_whole_masked(query, key, value, prefix):
    mask = (jnp.arange(_META_Q) < prefix)[None, :, None, None]
    out = attention_portable.xla_mainloop(attention_portable.Tiles(32, 32, attention_triton.BLOCK),
                                          query, key, value, _CAUSAL_SPANS)
    return jnp.where(mask, out, 0)


@jax.jit
def _causal_cut_masked(query, key, value, prefix):
    mask = (jnp.arange(_META_Q) < prefix)[None, :, None, None]
    cut = template.spans(_META_Q, _META_Q, ROWS, causal=True, lengths=jnp.full((ROWS,), prefix, jnp.int32))
    return jnp.where(mask, template.reference(query, key, value, cut), 0)


@hypothesis.settings(max_examples=10, deadline=None)
@hypothesis.given(prefix=st.integers(1, _META_Q - 1))
def test_a_causal_calls_first_queries_are_the_call_cut_to_them(prefix):
    """Causal prefix invariance: first `prefix` queries of a whole causal call match the cut call."""
    limit = jnp.asarray(prefix, jnp.int32)
    assert_as_exact(_causal_whole_masked, _causal_cut_masked, lambda seed: (*_dense_draw(seed), limit),
                    "causal call's first queries", seeds=SEEDS)


_DEC_ROWS, _DEC_KEYS, _DEC_HEADS, _DEC_KV = 2, 512, 8, 2


def _decode_spans(lengths):
    return template.spans(1, _DEC_KEYS, _DEC_ROWS, lengths=jnp.asarray(lengths, jnp.int32))


@functools.partial(jax.jit, static_argnames="slices")
def _sliced_step(query, key, value, lengths, *, slices: int):
    spans = _decode_spans(lengths)
    with generation.assumed("sm90"):
        rows, row_spans, _ = attention_decode.packed(query, spans, _DEC_KV)
        config = attention_decode.plan(rows, key, value, row_spans, None, scale=None,
                                       target=generation.gpu_target()).config
        with tuning.pinned({attention_mosaic.MosaicForward: config}):
            walked = attention_mosaic.forward(
                rows, key, value, row_spans, template.Hooks(), scale=None, natural=False,
                residuals=Kept.OUTPUT, interpret=True, out_dtype=jnp.float32, masked=True, splits=slices,
                subtracted=True)
            spec = attention_decode._spec(rows, row_spans, template.Hooks(), scale=None)
            if slices == 1:
                merged_rows = walked[0]
            else:
                assert isinstance(walked, attention_mosaic.SplitOutput)
                state = merged.merged_padded(spec, walked.padded, walked.stacked,
                                             queries=rows.shape[1], width=value.shape[-1])
                merged_rows = algebra.finish(spec, state, initial=True, normalized=True)[0]
        return decode_geometry.ungrouped_rows(merged_rows, _DEC_HEADS).astype(query.dtype)


@jax.jit
def _whole_step(query, key, value, lengths):
    return template.reference(query, key, value, _decode_spans(lengths))


@INTERPRETS
def test_a_decode_steps_keys_cut_into_any_slice_count_merge_to_its_attention_interpreted():
    """Decode split-count invariance (1, 2, 8 slices, including length-1/full extremes) holds Check 1."""
    def lengths_draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        q = jax.random.normal(streams[0], (_DEC_ROWS, 1, _DEC_HEADS, 64), jnp.bfloat16)
        k, v = (jax.random.normal(s, (_DEC_ROWS, _DEC_KEYS, _DEC_KV, 64), jnp.bfloat16) for s in streams[1:])
        lengths = (jnp.asarray((1, _DEC_KEYS) if seed == 0 else (_DEC_KEYS, 1), jnp.int32) if seed < 2
                   else jax.random.randint(jax.random.key(seed + 1000), (_DEC_ROWS,), 1, _DEC_KEYS + 1))
        return q, k, v, lengths

    counts = (1, 2, 8)
    keys = tuple(f"slices-{count}" for count in counts)
    assert_as_exact(
        lambda q, k, v, lens: {f"slices-{c}": _sliced_step(q, k, v, lens, slices=c) for c in counts},
        lambda q, k, v, lens: dict.fromkeys(keys, _whole_step(q, k, v, lens)),
        lengths_draw, "decode step cut into 1, 2, and 8 slices", seeds=SEEDS)
