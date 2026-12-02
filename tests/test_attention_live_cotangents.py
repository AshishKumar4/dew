"""Query-only pulls of an attention with frozen inputs; a key prologue's parameters are operands too."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from kernel_compile import lowered_for
from reference_error import FEWEST_SEEDS, assert_as_exact

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import attention as template, attention_mosaic as mosaic, attention_route as route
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


def _reference(q, k, v, scale, dy, *, side):
    def call(x, s):
        return scaled_dot_product_attention(x, k * s[None, None, :, None], v,
                                            key_value_seq_lengths=jnp.asarray([37, 19]), implementation="reference")
    if side:
        return jax.vjp(call, q, scale)[1](dy)
    return jax.vjp(lambda x: call(x, scale), q)[1](dy)[0]


@INTERPRETS
def test_only_queries_use_the_single_query_gradient_walk_against_the_reference():
    def step(q, k, v, scale, dy):
        hooks = _hooks(scale)
        spans = template.spans(q.shape[1], k.shape[1], q.shape[0], lengths=jnp.asarray([37, 19]))
        with generation.assumed("sm90", interpreted=True), generation.chosen(attention_mainloop="mosaic"):
            _, *saved = mosaic.forward(q, k, v, spans, hooks, residuals=template.Kept.SPLIT, interpret=True)
            return route._backward(q, k, v, spans, hooks, dy, residuals=tuple(saved), scale=None, natural=True,
                                   accurate=True, rounded=True, interpret=True, query_only=True)

    def ref(q, k, v, scale, dy):
        return _reference(q, k, v, scale, dy, side=False)
    assert_as_exact(jax.jit(step), jax.jit(ref), _draw, "frozen grouped keys and masked tail: dQ", seeds=FEWEST_SEEDS)


def test_a_live_key_prologue_scale_keeps_its_gradient_with_frozen_keys():
    def ours(q, k, v, scale, dy):
        spans = template.spans(q.shape[1], k.shape[1], q.shape[0], lengths=jnp.asarray([37, 19]))
        def call(x, s):
            return route.attend(x, k, v, spans, _hooks(s))
        return jax.vjp(call, q, scale)[1](dy)

    def ref(q, k, v, scale, dy):
        return _reference(q, k, v, scale, dy, side=True)
    args = _draw(0)
    assert np.any(np.abs(np.asarray(ref(*args)[1], np.float32)) > 1e-4)
    assert_as_exact(jax.jit(ours), jax.jit(ref), _draw, "frozen keys with a live key-prologue scale: dQ,dScale",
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
