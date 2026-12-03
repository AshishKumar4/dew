"""A mixer's heads normed and rotated by the attention call's prologues (`scaled_dot_product_attention`'s
`query_prologue` and `key_prologue`): an uncached call through the general kernel leaves its per-head QK-norm
and its rotation to them (`CausalSelfAttention._defers`, `MultiHeadLatentAttention._defers`), which the
template takes where it loads its heads and every other route before its call. Its output and gradients on
par with the same layer's heads normed and rotated before the call, as a call reading its logits (an open
`qk` collection) still takes them, on Qwen3's, Gemma's and Qwen3.5's attention and a latent attention (check
1)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from reference_error import assert_as_exact, dew_path, with_gradients

from dew.nn.inspection import QK
from dew.nn.kernels import generation
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import CausalSelfAttention
from dew.nn.mla import MultiHeadLatentAttention
from dew.nn.rope import YarnScaling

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
    # A latent attention's rope heads, trailing each head, rotated by halves, its query then scaled by
    # YaRN's mscale (DeepSeek V3's, factor 40, both mscales 1).
    "latent": lambda: MultiHeadLatentAttention(
        emb_features=WIDTH, num_heads=4, max_seq_len=TOKENS, q_lora_rank=48, kv_lora_rank=32,
        qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32, rope_theta=10000.0, rope_interleave=False,
        rope_scaling=YarnScaling(factor=40.0, original_max_position_embeddings=16, mscale=1.0,
                                 mscale_all_dim=1.0),
        norm_eps=1e-6, attention_bias=False, dtype=jnp.bfloat16),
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


@pytest.mark.parametrize("implementation", ["template", "xla"])
def test_a_loaded_wider_norm_scale_is_taken_before_the_call(implementation):
    """A float32 Qwen3 layer whose query norm's scale was loaded float64 (training keeps a loaded leaf as
    wide as it came), 2^130 on one head column the query projection makes 2^-30 of the others: the
    portable norm multiplies wide and its product, 2^100, is a float32, where the weight narrowed to the
    fp32 a kernel keeps its sides at first was inf and the query NaN (row 15217). The deferred call takes
    that norm before the attention call (`RMSNorm.rows`), as its eager call does: finite, and the eager
    call's (the layer with nothing deferred) bit for bit."""
    layer = CausalSelfAttention(dataclasses.replace(_context(norm_eps=1e-6, scale_after_cast=True),
                                                    dtype=jnp.float32))
    with jax.enable_x64(new_val=True):
        x = jax.random.normal(jax.random.key(0), (ROWS, TOKENS, WIDTH), jnp.float32)
        params = nn.unbox(layer.init(jax.random.key(1), x))
        projected = params["params"]["q_proj"]["kernel"]
        column = jnp.arange(projected.shape[-1]) % layer.ctx.head_dim == 0
        params["params"]["q_proj"]["kernel"] = jnp.where(column, projected * 2.0 ** -30, projected)
        scale = params["params"]["q_norm"]["scale"]
        params["params"]["q_norm"]["scale"] = jnp.where(jnp.arange(scale.shape[0]) == 0, 2.0 ** 130,
                                                        1.0).astype(jnp.float64)
        with generation.chosen(attention=implementation):
            deferred = layer.apply(params, x)
            eager = _probed(layer)(params, x)
    assert bool(jnp.all(jnp.isfinite(eager))), "the eager call's output is finite"
    np.testing.assert_array_equal(np.asarray(deferred), np.asarray(eager))


def test_a_deferred_qk_norm_lowers_in_an_h100s_kernel(monkeypatch):
    """A bfloat16 Qwen3 layer's uncached call at Qwen3's head width, 128, its QK-norm (rounded to bf16 before
    its weight) and rotation deferred to the template's prologues, lowered for a compile-only H100 with the
    template named: its norm's body (`RowNorm`, the portable norm's own) traces into the Mosaic forward's
    prologue, no checkpoint nor barrier there, and the kernel takes it: the launch the layer runs reads the
    norm's weight beside its query (a `Kind.WIDTH` side of its prologue), where a norm taken before the call,
    or a prologue taken by XLA before the launch (a head the kernel pads, as `LAYERS`' 32 wide), leaves it
    none (row 15225)."""
    from dew.nn.kernels.lowered import custom_calls
    from dew.nn.kernels.templates import attention as template, attention_mosaic

    launched = []
    run_bound = attention_mosaic.MosaicForward.run_bound

    def recorded(op, bound):
        launched.append(op.query_kinds)
        return run_bound(op, bound)

    monkeypatch.setattr(attention_mosaic.MosaicForward, "run_bound", recorded)
    layer = CausalSelfAttention(dataclasses.replace(_context(norm_eps=1e-6, scale_after_cast=True), head_dim=128))
    params, draw = _drawn(layer)
    x = draw(0)[1]
    with generation.assumed("sm90"), generation.chosen(attention="template", attention_mainloop="mosaic"):
        lowered = jax.jit(layer.apply).trace(params, x).lower(lowering_platforms=("cuda",))
    assert [call for call in custom_calls(lowered) if call.target == "mosaic_gpu_v2"], "no Mosaic launch"
    assert [kinds for kinds in launched if template.Kind.WIDTH in kinds], launched
