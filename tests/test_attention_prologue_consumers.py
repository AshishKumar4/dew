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


@pytest.mark.parametrize("family", LAYERS)
def test_a_prologued_mixer_call_is_on_par_with_its_heads_taken_before_it(family):
    """A bfloat16 layer's uncached call with its heads' norm and rotation in the attention call's
    prologues, through the template (its CPU mainloop taking them) and XLA (taking them first): its output
    and the gradients of its input and every parameter, the norms' weights among them, on par with the same
    layer's heads taken before the call (its logits read, `_probed`), from the float64 layer (check 1)."""
    layer = LAYERS[family]()
    _, draw = _drawn(layer)
    routes = ("template", "xla")

    def run_all(fn):
        grad_fn = with_gradients(fn)

        def call(*operands):
            results = {}
            for implementation in routes:
                with generation.chosen(attention=implementation):
                    results[implementation] = grad_fn(*operands)
            return results

        return call

    wide = layer.clone(dtype=jnp.float64) if family == "latent" else layer.clone(
        ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    truth = with_gradients(_probed(wide))
    assert_as_exact(run_all(layer.apply), dew_path(run_all(_probed(layer))), draw,
                    f"prologued {family} template and xla", seeds=SEEDS,
                    truth_fn=lambda *operands: dict.fromkeys(routes, truth(*operands)))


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


def test_a_qk_norm_reaches_the_launch_exactly_where_its_route_holds_it():
    """Qwen3's QK-norm and rotation (`RowNorm`, `rotation_prologue`) as a public call's prologues at its head
    width, 128, lowered for a compile-only H100 on the template: its Mosaic launch reads the norm's weight
    `[1, 128]` exactly where the route says its launches hold the query's prologue
    (`attention_route.holds_prologue`), the call taking both before it elsewhere, as its eager program
    does (row 15225: a launch that took the prologue in XLA passed for one that held it)."""
    from jax.sharding import Mesh

    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.kernels.lowered import custom_calls
    from dew.nn.kernels.templates import attention as template, attention_route
    from dew.nn.norms import RowNorm
    from dew.nn.rope import rotation_prologue

    tokens, heads, kv_heads, width = 256, 4, 2, 128
    held = []

    def call(query, key, value, query_weight, key_weight, cos, sin):
        norm = RowNorm(epsilon=1e-6, dtype="bfloat16", scale_offset=False, scale_after_cast=True)
        query_hook, key_hook = (rotation_prologue(cos, sin, width, tokens, norm=norm, weight=weight)
                                for weight in (query_weight, key_weight))
        spans = template.spans(tokens, tokens, 1, causal=True)
        spans = dataclasses.replace(spans, excluded=spans.form != "full")
        held.append(attention_route.holds_prologue(query, key, value, spans,
                                                   template.Hooks(query=query_hook, key=key_hook)))
        return scaled_dot_product_attention(query, key, value, causal=True, implementation="template",
                                            query_prologue=query_hook, key_prologue=key_hook)

    shapes = [((1, tokens, heads, width), jnp.bfloat16), *[((1, tokens, kv_heads, width), jnp.bfloat16)] * 2,
              *[((width,), jnp.float32)] * 2, *[((tokens, width // 2), jnp.float32)] * 2]
    # A mesh of the H100 the call lowers for: a norm taken before the call lowers its kernel for it.
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
          generation.chosen(attention_mainloop="mosaic")):
        lowered = jax.jit(call).trace(*(jax.ShapeDtypeStruct(*shape) for shape in shapes)).lower(
            lowering_platforms=("cuda",))
    launches = [found for found in custom_calls(lowered) if found.target == "mosaic_gpu_v2"]
    assert launches, "no Mosaic launch"
    # An H100's inference forward at width 128 holds Qwen3's prologue (its angles at their own columns,
    # each parameter loaded at its first read): the launch reads the norm's weight beside its query.
    assert held == [True], held
    assert any((1, width) in launch.operands for launch in launches), launches


def test_a_prologues_discarded_narrow_value_leaves_its_launches_holding_it():
    """A query prologue that forms a value it discards (four of its query's columns, which no family's
    accumulator layout tiles whole, `Family.sliced_columns`) beside its output (its query doubled), as a
    public call's at width 128 on the template, for a compile-only H100: its launches hold it
    (`attention_route.holds_prologue`), as they hold the prologue without the discarded value, its consumers
    running its program with its dead values dropped (`staged_prologue`). Judged on every value its traced
    program held, the discarded one refused every config, and the call took its prologue before the launch
    (row 15494)."""
    from dew.nn.kernels.templates import attention as template, attention_route
    from dew.nn.kernels.templates.hooks import Hook

    tokens, heads, kv_heads, width = 256, 4, 2, 128

    def doubled(query, positions):
        return query * 2

    def discarding(query, positions):
        _discarded = query[:, :4] * 3
        return query * 2

    query = jnp.zeros((1, tokens, heads, width), jnp.bfloat16)
    key = jnp.zeros((1, tokens, kv_heads, width), jnp.bfloat16)
    spans = template.spans(tokens, tokens, 1, causal=True)
    with generation.assumed("sm90"), generation.chosen(attention_mainloop="mosaic"):
        held = [attention_route.holds_prologue(query, key, key, spans, template.Hooks(query=Hook(fn)))
                for fn in (doubled, discarding)]
    assert held == [True, True], held


def test_a_call_whose_launch_holds_no_prologue_runs_its_eager_kernels():
    """A bfloat16 Qwen3 layer's uncached call at a head width no consumer holds its prologue at (256), traced
    for an H100 on the template: the call takes its prologues before it as its model's eager program does
    (`template.prologued` running `rope.rotation_prologue`'s whole form, its norm module's own call), so it
    routes the eager call's kernels, its norm's among them, each launched on the eager call's operands
    (taken by XLA as plain jnp, GH200's compiled forward held 32 MiB more and ran 10% longer than the eager
    one, M-NA-104; its norm's weight handed `[1, D]`, the norm kernel weighed none and the step held 74 MB
    more, M-NA-105)."""
    from jax.sharding import Mesh

    from dew.nn.programs import equations, opaque

    context = _context(norm_eps=1e-6, scale_after_cast=True)
    layer = CausalSelfAttention(dataclasses.replace(context, head_dim=256))
    x = jax.ShapeDtypeStruct((ROWS, TOKENS, WIDTH), jnp.bfloat16)
    params = jax.eval_shape(lambda key, inp: nn.unbox(layer.init(key, inp)), jax.random.key(0), x)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")

    def routed(call):
        with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
              generation.chosen(attention="template"), generation.routes() as routes):
            traced = jax.make_jaxpr(call)(params, x)
        launched = [tuple(str(v.aval) for v in eqn.invars) for eqn in equations(traced.jaxpr)
                    if opaque(eqn)]
        return {repr((route.choice, route.kernel)) for route in routes}, set(launched)

    assert routed(layer.apply) == routed(_probed(layer))
