"""A mixer's heads normed and rotated by the attention call's prologues (`scaled_dot_product_attention`'s
`query_prologue` and `key_prologue`): an uncached call through the general kernel leaves its per-head QK-norm
and its rotation to them (`CausalSelfAttention._defers`, `MultiHeadLatentAttention._defers`), which the
template takes where it loads its heads and every other route before its call. Its output and gradients on
par with the same layer's heads normed and rotated before the call, as a call reading its logits (an open
`qk` collection) still takes them, on Qwen3's, Gemma's and Qwen3.5's attention and a latent attention (check
1); a call that keeps its heads (a logits probe, a local layer) calls its norms as before."""

import dataclasses

import jax
import jax.numpy as jnp
import pytest
from flax import linen as nn
from reference_error import assert_as_exact, dew_path, with_gradients

from dew.nn.inspection import QK
from dew.nn.kernels import generation
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import CausalSelfAttention
from dew.nn.mla import MultiHeadLatentAttention
from dew.nn.norms import RMSNorm

ROWS, TOKENS, WIDTH = 2, 64, 128
SEEDS = 8
"""Check 1's declared seeds of each layer's prologued call against its heads taken before it."""


def _context(**fields) -> MixerContext:
    return MixerContext(emb_features=WIDTH, num_heads=4, num_kv_heads=2, head_dim=32, max_seq_len=TOKENS,
                        dtype=jnp.bfloat16, **fields)


LAYERS = {
    # Qwen3: each head normed, cast before its weight (modeling_qwen3.py:61-64), then rotated whole.
    "qwen3": lambda: CausalSelfAttention(_context(norm_eps=1e-6, scale_after_cast=True)),
    # Gemma 3's global layer: its norm's weight stored as `1 + w`, its logits at its query's own scale.
    "gemma": lambda: CausalSelfAttention(_context(norm_eps=1e-6, scale_offset=True,
                                                  attention_scale=24.0 ** -0.5, rope_theta=1e6)),
    # Qwen3.5's gated attention: a quarter of each head rotated, its gate split from the query projection.
    "qwen3.5": lambda: CausalSelfAttention(_context(norm_eps=1e-6, scale_offset=True, output_gate=True,
                                                    partial_rotary_factor=0.25,
                                                    partial_rotary_type='default')),
    # A latent attention's rope heads, trailing each head, rotated by halves.
    "latent": lambda: MultiHeadLatentAttention(
        emb_features=WIDTH, num_heads=4, max_seq_len=TOKENS, q_lora_rank=48, kv_lora_rank=32,
        qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32, rope_theta=10000.0, rope_interleave=False,
        rope_scaling=None, norm_eps=1e-6, attention_bias=False, dtype=jnp.bfloat16),
}


def _drawn(layer):
    """`layer`'s parameters, each moved off its initial value (a norm's weight its own), and a draw of an
    input and its output's cotangent by seed, bfloat16 values."""
    x = jnp.zeros((ROWS, TOKENS, WIDTH), jnp.bfloat16)
    params = nn.unbox(layer.init(jax.random.key(0), x))
    leaves, tree = jax.tree.flatten(params)
    keys = jax.random.split(jax.random.key(1), len(leaves))
    params = tree.unflatten([leaf + 0.1 * jax.random.normal(key, leaf.shape, leaf.dtype)
                             for leaf, key in zip(leaves, keys, strict=True)])

    def draw(seed):
        streams = jax.random.split(jax.random.key(seed))
        return (params, *(jax.random.normal(stream, (ROWS, TOKENS, WIDTH)).astype(jnp.bfloat16)
                          for stream in streams))

    return params, draw


def _probed(layer):
    """`layer`'s call with its `qk` collection open, its logits read: its heads normed and rotated before
    the attention call, as the layer took them before its prologues."""
    def call(params, x):
        return layer.apply(params, x, mutable=[QK])[0]
    return call


@pytest.mark.parametrize("implementation", ["template", "xla"])
@pytest.mark.parametrize("family", LAYERS)
def test_a_prologued_mixer_call_is_on_par_with_its_heads_taken_before_it(family, implementation):
    """A bfloat16 layer's uncached call with its heads' norm and rotation in the attention call's
    prologues, through the template (its CPU mainloop taking them) and XLA (taking them first): its output
    and the gradients of its input and every parameter, the norms' weights among them, on par with the same
    layer's heads taken before the call (its logits read, `_probed`), from the float64 layer (check 1)."""
    layer = LAYERS[family]()
    _, draw = _drawn(layer)

    def under(fn):
        def run(*operands):
            with generation.chosen(attention=implementation):
                return fn(*operands)
        return run

    wide = layer.clone(dtype=jnp.float64) if family == "latent" else layer.clone(
        ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    assert_as_exact(under(with_gradients(layer.apply)), dew_path(under(with_gradients(_probed(layer)))),
                    draw, f"prologued {family} {implementation}", seeds=SEEDS,
                    truth_fn=with_gradients(_probed(wide)))


def _called(layer, params, x, **kwargs) -> set[tuple[str, str]]:
    """The norm and rotation methods `layer`'s call over `x` runs: each RMS norm's (`weight`, `__call__`)
    by its name and the latent attention's own rotation (`_rotated`)."""
    seen = set()

    def watch(next_fun, args, named, context):
        module = context.module
        if isinstance(module, RMSNorm) or context.method_name == "_rotated":
            seen.add((module.name or type(module).__name__, context.method_name))
        return next_fun(*args, **named)

    with nn.intercept_methods(watch):
        layer.apply(params, x, **kwargs)
    return seen


def test_an_uncached_call_reads_its_norms_weights_and_a_probe_or_a_local_layer_calls_them():
    """Qwen3's uncached call reads its query and key norms' weights (`RMSNorm.weight`) and calls neither
    norm, its prologues taking them; the same call reading its logits (an open `qk` collection) and a
    sliding-window layer's call (local attention) call both norms as before. A latent attention's uncached
    call rotates none of its rope heads itself; reading its logits, it does."""
    layer = LAYERS["qwen3"]()
    params, draw = _drawn(layer)
    x = draw(0)[1]
    norms = {(name, method) for name in ("q_norm", "k_norm") for method in ("weight", "__call__")}
    assert _called(layer, params, x) & norms == {("q_norm", "weight"), ("k_norm", "weight")}
    assert {("q_norm", "__call__"), ("k_norm", "__call__")} <= _called(layer, params, x, mutable=[QK])
    local = CausalSelfAttention(_context(norm_eps=1e-6, scale_after_cast=True, sliding_window=16))
    assert {("q_norm", "__call__"), ("k_norm", "__call__")} <= _called(local, params, x)
    latent = LAYERS["latent"]()
    latent_params, latent_draw = _drawn(latent)
    rotation = {(latent.name or type(latent).__name__, "_rotated")}
    assert not _called(latent, latent_params, latent_draw(0)[1]) & rotation
    assert _called(latent, latent_params, latent_draw(0)[1], mutable=[QK]) & rotation == rotation

