"""A persistent forward on an H100 (`Tiles.persistent`, `attention_mosaic_launch._persisted`): a program a
multiprocessor, each walking its query tiles in turn while its rings run on across them, on par with the
reference interpreted over more tiles than programs, and its launch compiled unserialized and unspilled on a
compile-only H100."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS
from reference_error import assert_as_exact, equations
from test_attention_mosaic import SEEDS, WGMMA, _device, _pinned

from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_mosaic

ROWS, HEADS, KV_HEADS, PROGRAMS = 1, 4, 2, 3
"""Two query tiles of each of four heads, eight tiles on three programs: each walks two or three in turn,
its rings, its query's stage and its output's running on across them."""


def drawing(tokens: int, width: int):
    """A draw `(query, key, value)` by seed: unit Gaussians in bf16."""
    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 3)
        return tuple(jax.random.normal(stream, (ROWS, tokens, heads, width), jnp.float32).astype(jnp.bfloat16)
                     for stream, heads in zip(streams, (HEADS, KV_HEADS, KV_HEADS), strict=True))

    return draw


def _grids(fn, *args) -> list[tuple]:
    """The grids of the Pallas launches `fn` traces."""
    return [tuple(eqn.params["grid_mapping"].grid) for eqn in equations(jax.make_jaxpr(fn)(*args).jaxpr)
            if eqn.primitive.name == "pallas_call"]


@INTERPRETS
@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("tokens", [256, 200])
def test_a_persistent_forward_is_on_par_interpreted(tokens, width, causal):
    """An H100's forward pinned persistent (`Tiles.persistent`) on three programs, its tiles deferring their
    weighted values, under the interpreter: one program a multiprocessor, its output on par with the
    reference's (check 1), uneven query tiles among them."""
    spans = template.spans(tokens, tokens, ROWS, causal=causal)
    tiles = attention_mosaic.Tiles(64, 64, 2, 2, family=WGMMA, ahead=True, persistent=True)
    target = dataclasses.replace(generation.gpu_target("sm90"), multiprocessors=PROGRAMS)

    def ours(query, key, value):
        with _device(interpret=True, target=target), _pinned(tiles):
            return attention_mosaic.forward(query, key, value, spans, interpret=True)

    def reference(query, key, value):
        return template.reference(query, key, value, spans)

    draw = drawing(tokens, width)
    assert (PROGRAMS,) in _grids(ours, *draw(0)), "its launch runs a program a multiprocessor"
    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, f"persistent forward {tokens} {width}",
                    seeds=SEEDS)


@COMPILES_ON_CPU
def test_a_persistent_forward_compiles_unserialized_and_unspilled_on_an_h100():
    """Qwen3-8B's 32 heads over 8, 8,192 causal tokens at width 128, an H100's persistent forward deferring
    its weighted values at 64 x 128 on two consumers: every launch compiled by ptxas spilling nothing and
    certified, its warpgroup MMAs not serialized (`mosaic_failures`)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    tokens, heads, kv_heads, width = 8192, 32, 8, 128
    spans = template.spans(tokens, tokens, 1, causal=True)
    with generation.assumed("sm90"):
        query = jnp.zeros((1, tokens, heads, width), jnp.bfloat16)
        key = jnp.zeros((1, tokens, kv_heads, width), jnp.bfloat16)
        op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        config = op.completed(ba, attention_mosaic.Tiles(64, 128, 3, 2, family=WGMMA, ahead=True,
                                                         persistent=True))
        case = KernelCase("persistent forward", lambda: op.lowering(ba, config))
        found = compile_mosaic_kernels([case], "sm90")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)
