"""Attention probability dropout on Rime's attention: a dropping call's forward and gradients on par with the
reference path's (Check 1) across its visibility's forms and its dtypes."""

import contextlib

import jax
import jax.numpy as jnp
import pytest
from reference_error import assert_as_exact

from dew.nn.attention import scaled_dot_product_attention

RATE = 0.25
QUERIES, ROWS, HEADS, KV_HEADS, WIDTH = 100, 2, 4, 2, 32
SEEDS, SOFTCAP = 8, 0.5


def _own_documents() -> jax.Array:
    """Two rows of packed documents, the first's last ten tokens padding (id 0)."""
    return jnp.asarray([[1] * 30 + [2] * 40 + [3] * 20 + [0] * 10, [4] * 55 + [5] * 45], jnp.int32)


CASES = {
    "full-grouped": {},
    "causal-window": {"causal": True, "sliding_window": 24},
    "packed-documents": {"segment_ids": _own_documents},
    "sinks-softcap": {"causal": True, "sinks": True, "softcap": SOFTCAP},
}
DROPPED_CASES = (
    ("full-grouped", jnp.bfloat16),
    ("causal-window", jnp.float32),
    ("packed-documents", jnp.float16),
    ("sinks-softcap", jnp.bfloat16),
)


def _keywords(case: dict) -> dict:
    """A case's call keywords, its documents drawn."""
    return {name: value() if callable(value) else value for name, value in case.items() if name != "sinks"}


def _drawing(dtype, *, sinks: bool):
    def draw(seed: int):
        q_k, k_k, v_k, d_k, s_k = jax.random.split(jax.random.key(seed), 5)
        q = jax.random.normal(q_k, (ROWS, QUERIES, HEADS, WIDTH), dtype)
        k = jax.random.normal(k_k, (ROWS, QUERIES, KV_HEADS, WIDTH), dtype)
        v = jax.random.normal(v_k, (ROWS, QUERIES, KV_HEADS, WIDTH), dtype)
        do = jax.random.normal(d_k, (ROWS, QUERIES, HEADS, WIDTH), dtype)
        # The seed's key as its bits, a draw's leaves numbers alone (the call wraps them, `_pulled`).
        return (q, k, v, (jax.random.normal(s_k, (HEADS,), dtype) if sinks else None), do,
                jax.random.key_data(jax.random.key(seed)))

    return draw


def _pulled(case: dict, implementation: str):
    opts = _keywords(case)

    def run(query, key, value, sinks, dout, bits):
        rng = jax.random.wrap_key_data(bits)

        def call(q, k, v, s):
            return scaled_dot_product_attention(
                q, k, v, implementation=implementation, sinks=s,
                dropout_rate=RATE, dropout_rng=rng, deterministic=False, **opts)

        # Rime's arm declares its fp32 products TF32's, as its launch computes them (`TF32_PRODUCTS`).
        with (jax.default_matmul_precision("tensorfloat32") if implementation == "rime"
              else contextlib.nullcontext()):
            out, pull = jax.vjp(call, query, key, value, sinks)
            return (out, *pull(dout))

    return run


@pytest.mark.parametrize(("name", "dtype"), DROPPED_CASES,
                         ids=[f"{n}-{jnp.dtype(d).name}" for n, d in DROPPED_CASES])
def test_a_dropping_call_on_rime_is_on_par_with_the_reference_path_forward_and_backward(name, dtype):
    """A dropping call on Rime's attention, its forward and gradients, holds Check 1 against the reference
    path (one draw at the call's global places, Dew's and Rime's hash alike) across its forms and dtypes."""
    case = CASES[name]
    assert_as_exact(jax.jit(_pulled(case, "rime")), jax.jit(_pulled(case, "reference")),
                    _drawing(dtype, sinks=bool(case.get("sinks"))),
                    f"dropping {name} {jnp.dtype(dtype).name}", seeds=SEEDS)
