"""Query-only pulls of an attention with frozen inputs; a key prologue's parameters are operands too."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS, here
from kernel_compile import lowered_for
from reference_error import FEWEST_SEEDS, assert_as_exact

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import (
    attention as template,
    attention_mosaic as mosaic,
    attention_route as route,
)
from dew.nn.kernels.templates.hooks import Hook, Side


def _draw(seed):
    keys = jax.random.split(jax.random.key(seed), 5)
    shapes = [(2, 13, 4, 64), (2, 37, 2, 64), (2, 37, 2, 64), (2,), (2, 13, 4, 64)]
    return tuple(jax.random.normal(key, shape, jnp.float32).astype(jnp.bfloat16)
                 for key, shape in zip(keys, shapes, strict=True))


def _prologue(tile, places, scale):
    del places
    return tile * scale


def _hooks(scale):
    return template.Hooks(key=Hook(_prologue, (Side(scale, template.Kind.HEAD),)))


def _pull(q, k, v, scale, dy, *, side, reference):
    lengths = jnp.asarray([37, 19])
    spans = template.spans(q.shape[1], k.shape[1], q.shape[0], lengths=lengths)
    def call(x, s):
        if reference:
            return scaled_dot_product_attention(x, k * s[None, None, :, None], v,
                                                key_value_seq_lengths=lengths, implementation="reference")
        return route.attend(x, k, v, spans, _hooks(s))
    if side:
        return jax.vjp(call, q, scale)[1](dy)
    return jax.vjp(lambda x: call(x, scale), q)[1](dy)[0]


@INTERPRETS
@pytest.mark.parametrize("accurate", [False, True], ids=["output-residual", "refined"])
def test_only_queries_use_the_single_query_gradient_walk_against_the_reference(accurate):
    def step(q, k, v, scale, dy):
        hooks = _hooks(scale)
        spans = template.spans(q.shape[1], k.shape[1], q.shape[0], lengths=jnp.asarray([37, 19]))
        kept = template.Kept.SPLIT if accurate else template.Kept.OUTPUT
        with generation.assumed("sm90", interpreted=True), generation.chosen(attention_mainloop="mosaic"):
            _, *saved = mosaic.forward(q, k, v, spans, hooks, residuals=kept, natural=accurate,
                                       interpret=True)
            return route._backward(q, k, v, spans, hooks, dy, residuals=tuple(saved), scale=None,
                                   natural=accurate, accurate=accurate, rounded=True, interpret=True,
                                   query_only=True)

    def ref(*args):
        return _pull(*args, side=False, reference=True)
    label = f"frozen keys over a masked tail: dQ, accurate={accurate}"
    assert_as_exact(jax.jit(step), jax.jit(ref), _draw, label, seeds=FEWEST_SEEDS)


@pytest.mark.parametrize("side", [False, True], ids=["query-hvp", "key-scale-gradient"])
def test_a_cached_query_or_key_prologue_pullback_matches_the_independent_reference(side):
    def arm(reference):
        def run(q, k, v, scale, dy):
            def query_pull(x):
                return _pull(x, k, v, scale, dy, side=side, reference=reference)
            if side:
                return query_pull(q)
            # Differentiate the returned dQ with a nonuniform direction at the next order.
            return jax.jvp(query_pull, (q,), (dy,))
        return jax.jit(run)
    if side:
        assert np.count_nonzero(arm(reference=True)(*_draw(0))[1]) == 2
    assert_as_exact(arm(reference=False), arm(reference=True), _draw, f"frozen-cache VJP: side={side}",
                    seeds=FEWEST_SEEDS)


@pytest.mark.gpu
@pytest.mark.skipif(here() != "sm90", reason="sm90 cached attention accuracy")
def test_a_native_cached_read_uses_the_query_walk_and_matches_the_reference():
    """Judge the actual NormalAttention VJP: the context is frozen, its projected keys/values populated,
    and different numbers of keys are live per row. Also verify this exact shape does not fall back."""
    from dew.nn.attention_blocks import CROSS_KEY, CROSS_VALUE, NormalAttention

    batch, queries, tokens, heads, kv_heads, width = 2, 129, 257, 4, 2, 64
    module = NormalAttention(256, heads, width, kv_heads=kv_heads, use_bias=False, cache_length=tokens,
                             dtype=jnp.bfloat16)

    shapes = [(batch, queries, 256), (batch, tokens, kv_heads, width), (batch, tokens, kv_heads, width),
              (256, heads, width), (heads, width, 256), (batch, queries, 256)]

    def draw(seed):
        seeds = jax.random.split(jax.random.key(seed), len(shapes))
        return tuple((jax.random.normal(key, shape, jnp.float32) * 0.125).astype(jnp.bfloat16)
                     for key, shape in zip(seeds, shapes, strict=True))

    def layer(x, key, value, wq, wo, dy):
        variables = {"params": {"to_q": {"kernel": wq}, "to_out_0": {"kernel": wo}},
                     "cache": {CROSS_KEY: key, CROSS_VALUE: value}}
        def f(x):
            return module.apply(variables, x, cached=True, key_value_seq_lengths=jnp.asarray([257, 113]))
        return jax.vjp(f, x)[1](dy)[0]

    def reference(x, key, value, wq, wo, dy):
        def f(x):
            dtype = jnp.promote_types(x.dtype, jnp.float32)
            q = jnp.einsum("bqc,chd->bqhd", x, wq, preferred_element_type=dtype).astype(x.dtype)
            result = scaled_dot_product_attention(q, key, value, implementation="reference",
                                                  key_value_seq_lengths=jnp.asarray([257, 113]))
            return jnp.einsum("bqhd,hdo->bqo", result, wo, preferred_element_type=dtype).astype(x.dtype)
        return jax.vjp(f, x)[1](dy)[0]

    specs = tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in shapes)
    lowered = lowered_for(layer, specs, "sm90")
    calls = kernel_calls(lowered, unrun=True)
    assert any(c.name.startswith("attention_dq") for c in calls)
    assert not any(c.name.startswith("attention_dkv") for c in calls)
    assert_as_exact(jax.jit(layer), jax.jit(reference), draw, "native NormalAttention frozen cache, dQuery",
                    seeds=FEWEST_SEEDS)


@pytest.mark.gpu
@pytest.mark.skipif(here() != "sm90", reason="sm90 key-prologue gradient accuracy")
def test_a_native_live_key_scale_matches_its_full_reference():
    def actual(*args):
        with generation.chosen(attention_mainloop="mosaic"):
            return _pull(*args, side=True, reference=False)
    def ref(*args):
        return _pull(*args, side=True, reference=True)
    assert_as_exact(jax.jit(actual), jax.jit(ref), _draw, "native frozen keys with live scale: dQ,dScale",
                    seeds=FEWEST_SEEDS)


@COMPILES_ON_CPU
@pytest.mark.parametrize("side", [False, True], ids=["frozen", "live-key-scale"])
def test_the_compiled_pullback_does_not_drop_a_needed_key_gradient(side):
    dt = jnp.bfloat16
    q = jax.ShapeDtypeStruct((2, 512, 16, 128), dt)
    k = jax.ShapeDtypeStruct((2, 2048, 4, 128), dt)
    scale = jax.ShapeDtypeStruct((4,), dt)
    spans = template.spans(512, 2048, 2, lengths=jnp.asarray([2048, 1827]))

    def run(q, k, v, scale, dy):
        def call(x, s):
            return route.attend(x, k, v, spans, _hooks(s))
        if side:
            return jax.vjp(call, q, scale)[1](dy)
        return jax.vjp(lambda x: call(x, scale), q)[1](dy)

    with generation.chosen(attention_mainloop="mosaic"):
        lowered = lowered_for(run, (q, k, k, scale, q), "sm90")
    calls = kernel_calls(lowered, unrun=True)
    if side:
        assert any(c.name.startswith("attention_dkv") for c in calls)
    else:
        assert any(c.name.startswith("attention_dq") for c in calls)
        assert not any(c.name.startswith("attention_dkv") for c in calls)
