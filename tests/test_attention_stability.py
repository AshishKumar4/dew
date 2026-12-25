"""Rime's attention at the inputs its guarantees name (docs/design/kernel-templates.md, App. A): one table of
families and dtypes, each a training step's output and gradients on par with XLA's path from float64 (check 1,
its rows of float64 zero exactly zero), against the independent reference path, which draws a dropout's keys
as Rime's launch does.

- Peaked rows: each query's keys led by one at a logit far above the rest, where a backward's `D` formed apart
  from its score cotangents' products leaves a residue on the one key the truth's cancels.
- Peaked rows under dropout, whose `D` is its keys' own (`P z dP`).
- Rows that see no key (a causal call's queries before its documents' every key), whose output and gradients
  are zero.
- A head's sink beside one key a query, the sink its only rival.
- A float16 training step of loss-scaled cotangents near float16's largest, whose score cotangents' products
  cancel past it in one float16 product where the truth's gradient is finite: its reference the path at the
  cotangents unscaled, its gradients scaled back, which overflows as written.
"""

import jax
import jax.numpy as jnp
import pytest
from reference_error import FEWEST_SEEDS, assert_as_exact, with_gradients

from dew.nn import attention

SHAPE = (1, 128, 2, 64)
"""A call's `[B, S, H, D]`: two tiles of keys a row, two heads."""
PEAK = 4.0
"""Each key its own query's multiple: a causal query's own key's logit about `PEAK * sqrt(D)`, 32, its earlier
keys' about `PEAK` times a unit Gaussian."""


def _peaked(seed: int, dtype) -> list[jax.Array]:
    """Queries drawn from unit Gaussians, each leading its own key (a causal call's last), and the values."""
    query, value = (jax.random.normal(each, SHAPE) for each in jax.random.split(jax.random.key(seed), 2))
    return [each.astype(dtype) for each in (query, PEAK * query, value)]


LOSS_SCALE = 2.0 ** 13
"""The loss scale a float16 training step's cotangents carry near float16's largest."""


def _cotangent(seed: int, dtype, scale: float = 1.0) -> jax.Array:
    return (scale * jax.random.normal(jax.random.key(seed + 7), SHAPE)).astype(dtype)


def _unscaled(reference, scale: float):
    """`reference` (`with_gradients`') at its cotangent over `scale`, its gradients times `scale` after: the
    same gradients (linear in the cotangent, `scale` a power of two), its products at the cotangents' own
    range, where at the scaled ones its float16 products overflow though the truth's gradients are
    finite."""
    def run(*arguments):
        out, *gradients = reference(*arguments[:-1], arguments[-1] / jnp.asarray(scale, arguments[-1].dtype))
        return out, *(each * jnp.asarray(scale, each.dtype) for each in gradients)

    return run


def _call(**given):
    def run(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, causal=True, precision="default",
                                                      **given)
    return run


def _family(name: str, dtype):
    """The family's call on `implementation`, its draw and its cotangents' loss scale: `(call(implementation),
    draw(seed), scale)`."""
    match name:
        case "peaked rows":
            return (lambda implementation: _call(implementation=implementation),
                    lambda seed: (*_peaked(seed, dtype), _cotangent(seed, dtype)), 1.0)
        case "peaked rows under dropout":
            rng = jax.random.key(11)
            return (lambda implementation: _call(implementation=implementation, dropout_rate=0.25,
                                                 dropout_rng=rng, deterministic=False),
                    lambda seed: (*_peaked(seed, dtype), _cotangent(seed, dtype)), 1.0)
        case "rows that see no key":
            # Documents of 32 tokens whose first 4 keys are padding: a document's first 4 queries see none.
            segments = (jnp.arange(SHAPE[1]) // 32 + 1)[None].astype(jnp.int32)
            valid = (jnp.arange(SHAPE[1]) % 32 >= 4)[None]
            return (lambda implementation: _call(implementation=implementation, segment_ids=segments,
                                                 max_segments=SHAPE[1] // 32, key_valid=valid),
                    lambda seed: (*_peaked(seed, dtype), _cotangent(seed, dtype)), 1.0)
        case "a sink beside one key":
            sinks = jnp.full((SHAPE[2],), 2.0, jnp.float32)
            return (lambda implementation: _call(implementation=implementation, sinks=sinks,
                                                 sliding_window=1),
                    lambda seed: (*_peaked(seed, dtype), _cotangent(seed, dtype)), 1.0)
        case "loss-scaled cotangents near float16's largest":
            return (lambda implementation: _call(implementation=implementation),
                    lambda seed: (*_peaked(seed, dtype), _cotangent(seed, dtype, LOSS_SCALE)), LOSS_SCALE)
    raise ValueError(name)


CASES = [
    ("peaked rows", jnp.bfloat16), ("peaked rows", jnp.float32), ("peaked rows under dropout", jnp.bfloat16),
    ("rows that see no key", jnp.bfloat16), ("a sink beside one key", jnp.bfloat16),
    ("loss-scaled cotangents near float16's largest", jnp.float16),
]


@pytest.mark.parametrize(("family", "dtype"), CASES,
                         ids=[f"{name}-{jnp.dtype(dtype).name}" for name, dtype in CASES])
def test_rimes_attention_holds_check_1_at_its_stability_families(family, dtype):
    """Each family's training step on Rime's launch on par with the reference path from float64 (check 1); a
    loss-scaled one's reference at its cotangents unscaled (`_unscaled`), whose own products stay in range."""
    call, draw, scale = _family(family, dtype)
    reference = with_gradients(call("reference"))
    assert_as_exact(jax.jit(with_gradients(call("rime"))),
                    jax.jit(reference if scale == 1.0 else _unscaled(reference, scale)), draw,
                    f"rime {family} {jnp.dtype(dtype).name}", seeds=FEWEST_SEEDS)
