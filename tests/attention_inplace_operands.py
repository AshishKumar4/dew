"""GPU-tier cells verifying in-place aliased Mosaic fused backward launches hold Check 1 inside the route's
full forward+backward XLA program (`output_to_operand_aliasing` / dynamic-slice fusion)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_matrix import operands
from attention_oracle import kept, traced_attention_terms
from reference_error import assert_as_exact
from test_attention_mosaic import ON_HOPPER

from dew.nn.attention import AttentionImpl, scaled_dot_product_attention
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_mosaic,
    attention_mosaic_derivation,
    attention_route,
    bundles,
)
from dew.nn.precision import at_least_fp32

TILES = attention_mosaic.BackwardTiles
CALLS = {
    "fused-64": (64, 8, 2, TILES(128, 64, 2, 2, fused=True, family="wgmma.fed")),
    "fused-128": (128, 8, 2, TILES(64, 64, 2, 2, fused=True, family="wgmma.fed")),
    "producer-64": (64, 8, 2, TILES(128, 64, 2, 2, fused=True, family="wgmma")),
    "producer-128": (128, 8, 2, TILES(64, 64, 2, 2, fused=True, family="wgmma")),
    "shared-256": (256, 8, 4, TILES(64, 64, 2, 2, fused=True, family="wgmma.fed", shared_keys=True)),
}
LENGTH, HEADS, SEEDS, WINDOW = 1024, 8, 8, 256
SPANNED = {"fused-64": 64, "fused-128": 128}


def _route(causal: bool, implementation: AttentionImpl = "template"):
    def step(query, key, value, dout):
        def loss(q, k, v):
            out = scaled_dot_product_attention(q, k, v, implementation=implementation, causal=causal)
            summed = at_least_fp32(out.dtype)
            return (out.astype(summed) * dout.astype(summed)).sum()

        return jax.grad(loss, argnums=(0, 1, 2))(query, key, value)

    return step


def _terms(keep, *, output: bool = False):
    def terms(query, key, value, dout):
        found = traced_attention_terms(query, key, value, dout, jnp.asarray(keep))
        return tuple(found) if output else tuple(found[1:])

    return terms


@ON_HOPPER
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
@pytest.mark.parametrize("name", CALLS)
def a_routes_one_launch_backward_is_on_par_on_an_h100(name: str, causal: bool) -> None:
    width, heads, kv_heads, config = CALLS[name]

    def ours(*inputs):
        with tuning.pinned({attention_mosaic.MosaicBackward: config}):
            return _route(causal)(*inputs)

    assert_as_exact(jax.jit(ours), jax.jit(_route(causal, "reference")),
                    operands(width, heads, kv_heads, jnp.bfloat16),
                    f"one launch {name} {'causal' if causal else 'full'}", seeds=SEEDS,
                    terms=_terms(kept(LENGTH, LENGTH, causal=causal)))


def one_launch(width: int, step_operands: tuple) -> TILES:
    query, key, value, dout = step_operands
    spans = _spans()
    _, *residuals = jax.eval_shape(lambda q, k, v: attention_mosaic.forward(
        q, k, v, spans, None, residuals=template.Kept.SPLIT), query, key, value)
    op, args = attention_mosaic._backward_call(query, key, value, spans, None, dout, tuple(residuals),
                                               scale=None, natural=attention_mosaic.NATURAL,
                                               accurate=attention_mosaic.ACCURATE)
    ba, target = op.bind(*args, interpret=False), generation.gpu_target()
    fed = bundles.named("wgmma.fed", query.dtype, None)

    def fed_fused(rows: int, walked: int, consumers: int) -> TILES:
        return TILES(walked, rows, 2, consumers, fused=True, family=fed.name)

    taken = attention_mosaic_derivation._derived(fed, query.dtype, key.shape[1], query.shape[1], fed_fused,
                                                 lambda config: op.legal(ba, config, target),
                                                 least_held=attention_mosaic_derivation._role_rows,
                                                 overlapped=True)
    assert taken is not None, f"no one-launch fed-ring config holds packed windowed call at width {width}"
    return taken


def _segments() -> np.ndarray:
    lengths = (300, 400, 200)
    return np.concatenate([np.repeat(np.arange(1, 4), lengths), np.zeros(LENGTH - sum(lengths), int)])[None]


def _spans() -> template.KeySpans:
    return template.spans(LENGTH, LENGTH, 1, causal=True, sliding_window=WINDOW,
                          segment_ids=jnp.asarray(_segments(), jnp.int32))


def _spanned(width: int, implementation: str):
    segments = _segments()

    def step(query, key, value, dout):
        spans = _spans()

        def attended(q, k, v):
            return jnp.asarray(template.reference(q, k, v, spans) if implementation == "reference"
                               else attention_route.attend(q, k, v, spans))

        out, pull = jax.vjp(attended, query, key, value)
        return (out, *pull(dout))

    return step, kept(LENGTH, LENGTH, causal=True, sliding_window=WINDOW, segment_ids=segments)


@ON_HOPPER
@pytest.mark.parametrize("name", SPANNED)
def a_span_calls_one_launch_is_on_par_on_an_h100(name: str) -> None:
    width = SPANNED[name]
    step, keep = _spanned(width, "template")

    def ours(*step_operands):
        config = one_launch(width, step_operands[:4])
        with tuning.pinned({attention_mosaic.MosaicBackward: config}):
            return step(*step_operands)

    assert_as_exact(jax.jit(ours), jax.jit(_spanned(width, "reference")[0]),
                    operands(width, HEADS, 2, jnp.bfloat16),
                    f"span call one launch {name}", seeds=SEEDS, terms=_terms(keep, output=True))
