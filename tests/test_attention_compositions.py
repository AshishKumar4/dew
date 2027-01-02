"""Composed attention variants (`forgetting_attention`, `differential_attention`) and their forget prefix's
sums, each held to its logits written out (check 1)."""


import jax
import jax.numpy as jnp
from attention_oracle import qkv
from reference_error import assert_as_exact, with_gradients

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.differential_attention import differential_attention
from dew.nn.forgetting_attention import forgetting_attention

SEEDS = 8
DIFFERENTIAL_SEEDS = 128
ROWS, LENGTH, HEADS, KV_HEADS, WIDTH = 2, 96, 4, 2, 32


def _cotangent(seed: int, shape: tuple) -> jax.Array:
    return jax.random.normal(jax.random.PRNGKey(seed + 1000), shape, jnp.bfloat16)


def _forgetting(segment_ids=None, implementation="rime"):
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
    """FoX causal forgetting attention holds Check 1 (unpacked and packed) on both `rime` and `auto`."""
    def draw(seed):
        query, key, value = qkv((ROWS, LENGTH, HEADS, WIDTH), jnp.bfloat16, seed=seed,
                                kv_shape=(ROWS, LENGTH, KV_HEADS, WIDTH))
        gates = jax.random.normal(jax.random.PRNGKey(seed + 500), (ROWS, LENGTH, HEADS), jnp.float32) + 2.0
        return query, key, value, gates, _cotangent(seed, (ROWS, LENGTH, HEADS, WIDTH))

    routes = ("rime", "auto")
    for packed in (False, True):
        segment_ids = jnp.repeat(jnp.asarray([[1] * 40 + [2] * 56]), ROWS, axis=0) if packed else None
        arms = {route: with_gradients(_forgetting(segment_ids, route)[0]) for route in routes}
        ref = with_gradients(_forgetting(segment_ids, "rime")[1])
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
