"""GPU-tier cells verifying prescaled Triton dK/dV launches hold Check 1 and repeat bit-for-bit on H100."""

import jax
import jax.numpy as jnp
import pytest
from attention_oracle import kept, traced_attention_terms
from gpu_flow import repeats_bit_for_bit
from reference_error import assert_as_exact
from test_attention_mosaic import ON_HOPPER

from dew.nn.attention import AttentionImpl, scaled_dot_product_attention
from dew.nn.kernels import generation

LENGTH, SEEDS, REPEATS = 1024, 8, 5
CALLS: dict[str, tuple] = {
    "gemma-softcap-256": (256, 16, 8, jnp.bfloat16, 50.0, "auto", None),
    "triton-bf16-128": (128, 32, 8, jnp.bfloat16, None, "template", "triton"),
    "template-fp32-128": (128, 32, 8, jnp.float32, None, "template", None),
}


def _step(name: str, implementation: AttentionImpl):
    softcap, mainloop = CALLS[name][4], CALLS[name][6]

    def step(query, key, value, dout):
        out, pull = jax.vjp(lambda q, k, v: scaled_dot_product_attention(
            q, k, v, implementation=implementation, causal=True, softcap=softcap), query, key, value)
        return (out, *pull(dout))

    if mainloop is None or implementation == "reference":
        return step

    def chosen(*operands):
        with generation.chosen(attention_mainloop=mainloop):
            return step(*operands)

    return chosen


def _drawn(name: str):
    width, heads, kv_heads, dtype, *_ = CALLS[name]

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 4)
        query, dout = (jax.random.normal(stream, (1, LENGTH, heads, width), dtype) for stream in streams[:2])
        key, value = (jax.random.normal(s, (1, LENGTH, kv_heads, width), dtype) for s in streams[2:])
        return query, (0.3 * key).astype(dtype), value, dout

    return draw


@ON_HOPPER
@pytest.mark.parametrize("name", CALLS)
def a_prescaled_tritons_backward_is_on_par_and_repeats_on_an_h100(name: str) -> None:
    softcap, implementation = CALLS[name][4], CALLS[name][5]
    keep = kept(LENGTH, LENGTH, causal=True)
    ours = jax.jit(_step(name, implementation))
    assert_as_exact(ours, jax.jit(_step(name, "reference")), _drawn(name), name, seeds=SEEDS,
                    terms=lambda q, k, v, do: tuple(traced_attention_terms(
                        q, k, v, do, keep, softcap=softcap)[:4]))
    repeats_bit_for_bit(ours, *_drawn(name)(0), runs=REPEATS,
                        names=[f"{name}'s {leaf}" for leaf in ("output", "dQ", "dK", "dV")])
