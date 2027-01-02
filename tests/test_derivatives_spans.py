"""Marked spans (`dew.nn.derivatives.marked`): a span's program held at the key of what its trace reads
(`derivatives._span_key`, `_SPANS`) and taken at a later call alike, a parameter's boxed axes, a saved
pullback's program and a manual axis among them; one whose function no statement holds traced at each call and
counted (`derivations.spans`)."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn


def test_a_quantized_attentions_recomputing_backward_applied_past_its_models_call_reads_its_calls_rule():
    """Causal attention on Rime's launch a declared derivative wraps (`derivatives.declared_derivative`), its
    backward recomputing the attention's own pullback from the queries, keys and values it saved, in a model
    Dew quantizes (`Quantization(dtype="int8")`): its pullback applied once the model's call returned reads
    the rule the call held (`dew.nn.qwix_rules.held_rules`), so the values' gradient is exactly the one the
    pullback gives within the call, under the rule's quantized logits, never the whole products' (over
    width 16, the second query 4 e0 and the first key e0, the second zero: a logit of (127 / 127.5)^2 at
    the first key, not 1)."""
    pytest.importorskip("qwix")
    from dew.nn import derivatives
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.derivative_kinds import Protected
    from dew.quantization import Quantization

    def attended(query, key, value):
        return scaled_dot_product_attention(query, key, value, causal=True, implementation="rime")

    declared = derivatives.declared_derivative(
        Protected(), attended, lambda *operands: (attended(*operands), operands),
        lambda saved, cotangent: jax.vjp(attended, *saved)[1](cotangent))
    pulled = []

    class Attending(nn.Module):
        @nn.compact
        def __call__(self, query, key, value):
            out, pull = jax.vjp(declared, query, key, value)
            pulled.append(pull)
            return out, pull(jnp.ones_like(out))[2]

    query = jnp.zeros((1, 2, 1, 16), jnp.float32).at[0, 1, 0, 0].set(4.0)
    key = jnp.zeros((1, 2, 1, 16), jnp.float32).at[0, 0, 0, 0].set(1.0)
    value = jnp.ones((1, 2, 1, 16), jnp.float32)
    out, within = Quantization(dtype="int8").apply(Attending()).apply({}, query, key, value)
    _, _, past = pulled[-1](jnp.ones_like(out))
    _, whole = Attending().apply({}, query, key, value)
    np.testing.assert_array_equal(np.asarray(past), np.asarray(within), strict=True)
    assert not np.array_equal(np.asarray(within), np.asarray(whole)), (within, whole)


def test_a_held_declared_derivative_differentiates_where_no_quantization_is_installed():
    """A marked span over a declared derivative, differentiated under `jax.jit` in a process where Qwix cannot
    be imported (Dew's core alone): its call holds no providers' rules (`dew.nn.qwix_rules.held_rules`), and
    its rule, traced past the call, reads none, importing nothing of Qwix's."""
    from process_support import fresh

    script = """
import json, sys
sys.modules["qwix"] = None
import jax, jax.numpy as jnp
from dew.nn import derivative_kinds, derivatives

doubled = derivatives.declared_derivative(derivative_kinds.Protected(), lambda x: x * 2.0,
                                          lambda x: (x * 2.0, None),
                                          lambda saved, cotangent: (cotangent * 2.0,))
span = derivatives.marked(derivative_kinds.Algebra(), doubled)
value, slope = jax.jit(jax.value_and_grad(lambda x: jnp.sum(span(x))))(jnp.ones((4,), jnp.float32))
print(json.dumps({"value": float(value), "slope": float(slope[0])}))
"""
    assert fresh(script, platforms="cpu") == {"value": 8.0, "slope": 2.0}


def test_a_symbolic_reverse_saves_only_the_factor_its_gradient_reads():
    """With the same argument types either factor can be frozen. The forward must see which one."""
    from dew.nn.derivative_kinds import Protected
    from dew.nn.derivatives import declared_derivative

    def forward(x, y):
        return x.value * y.value, (y.value if x.perturbed else None, x.value if y.perturbed else None)

    def backward(factors, bar):
        return tuple(None if factor is None else factor * bar for factor in factors)

    product = declared_derivative(Protected(), lambda x, y: x * y, forward, backward,
                                  symbolic_zeros=True)
    for live, expected in ((0, 3.0), (1, 2.0), ((0, 1), (3.0, 2.0))):
        got = jax.jit(jax.grad(product, argnums=live))(2.0, 3.0)
        np.testing.assert_array_equal(got, expected)


@jax.custom_vjp
def _cubed(x):
    """A cube under a custom rule: JAX's pullback of it (`jax.vjp`) holds a linearized program whose rule's
    backward is a callable, which no statement states."""
    return x * x * x


_cubed.defvjp(lambda x: (x * x * x, x), lambda x, cotangent: (3.0 * x * x * cotangent,))
