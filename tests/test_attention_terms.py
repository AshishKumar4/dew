"""An attention layer's terms computed from its own input (`dew.nn.attention_terms`, theme M71): a head's
max-L2 clip, a query's log-ratio temperature and an input-conditioned relative-position bias, each against
its formula written here."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from jax.core import ShapedArray
from model_support import attending
from reference_error import assert_as_exact

from dew.nn.attention_terms import QKClip, RelativeBias
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import CausalSelfAttention

FEATURES, HEADS, KV_HEADS, WIDTH, ROWS, LENGTH = 16, 4, 2, 8, 2, 9
SEEDS = {"terms": 8}
"""Check 1's declared seeds for each site of the file."""

TERMS = {"qk_clip": QKClip(1.5), "temperature_tuning": (4.0, 0.5), "temperature_form": "log_ratio",
         "relative_bias": RelativeBias(rank=3, extent=5, clip=2.0, temperature=True), "projected_sinks": True}
"""A layer clipping its heads (at a threshold its drawn heads exceed), tuning each query's temperature past
its fourth place, biasing each query by its distance from a key within five places, and weighing each
query's own sink, projected from its input (rows 12933, 12934)."""


def _layer(dtype=jnp.float32) -> CausalSelfAttention:
    return CausalSelfAttention(MixerContext(
        emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=WIDTH, max_seq_len=16,
        qk_norm=False, dtype=dtype), nope=True, **TERMS)


BANDED = 1536
"""A call's length past its relative band's width (`band.band_width(5)`, 1280 columns), where a layer scored
at its indices biases its attention through the band."""


def test_a_layer_scored_at_its_indices_biases_through_a_band_as_it_does_written_out():
    """A layer scored over more keys than its band holds, with no places given (its places its indices) and
    no QK-Clip maxima sown, biases its attention by the band about each query (`relative_band`, row 13138):
    on the attention template, which reads the band a tile at a time, its program stages no `[B, H, Q, K]`
    bias or score, where the same call with its places stated (`positions`, which takes the bias written
    out, `relative_logits`) stages it; a route that writes the bias out (a forced reference) stages
    no band, only the bias written out (row 13503); and its output and every
    gradient are on par with that call's on the template (check 1, the written-out call in float64 the
    truth)."""
    from dew.batch import coordinates
    from dew.nn.inputs import AttentionMetadata, MixerCall
    from dew.nn.kernels import generation
    from dew.nn.programs import equations

    layer = CausalSelfAttention(MixerContext(
        emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=WIDTH, max_seq_len=BANDED,
        qk_norm=False, dtype=jnp.float32), nope=True, **TERMS)
    stated = MixerCall(AttentionMetadata(coordinates=coordinates(
        (1, BANDED), positions=jnp.arange(BANDED)[None])))

    def draw(seed):
        rng = np.random.default_rng([0xBA4D, seed])
        x = rng.normal(size=(1, BANDED, FEATURES)).astype(np.float32)
        params = jax.tree.map(lambda leaf: jnp.asarray(rng.normal(scale=0.5, size=leaf.shape), leaf.dtype),
                              nn.unbox(layer.init(jax.random.key(seed), x)))
        return params, x

    def stepped(net, call):
        def summed(params, x):
            out = net.apply(params, x, call)
            return jnp.sum(out ** 2), out
        step = jax.jit(jax.value_and_grad(summed, argnums=(0, 1), has_aux=True))

        def run(params, x):
            (_, out), grads = step(params, x)
            return {"out": out, "grads": grads}
        return run

    def staged(call) -> set:
        params, x = draw(0)
        program = jax.make_jaxpr(lambda params, x: layer.apply(params, x, call))(params, x)
        return {var.aval.shape for eqn in equations(program.jaxpr) for var in eqn.outvars
                if isinstance(var.aval, ShapedArray) and jnp.issubdtype(var.aval.dtype, jnp.floating)}

    quadratic = (1, HEADS, BANDED, BANDED)
    with generation.chosen(attention="template"):
        assert quadratic not in staged(MixerCall()) and quadratic in staged(stated)
    # A route that writes the bias out (a forced reference: this layer's sinks hand XLA's to it too) stages
    # no band, only the bias written out (row 13503).
    from dew.nn.kernels.templates import band

    spec = TERMS["relative_bias"]
    assert isinstance(spec, RelativeBias)
    banded = (1, HEADS, BANDED, band.band_width(spec.extent))
    with generation.chosen(attention="reference"):
        assert banded not in staged(MixerCall()) and quadratic in staged(MixerCall())
    # The truth over the draw the harness widens (`assert_as_exact`).
    wide = stepped(layer.clone(ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64)), stated)
    assert_as_exact(attending("template")(stepped(layer, MixerCall())),
                    attending("template")(stepped(layer, stated)), draw, "a relative bias as a band",
                    seeds=SEEDS["terms"], truth_fn=attending("reference")(wide))


def test_a_bidirectional_layer_holds_no_relative_bias():
    """A relative bias reads each query's backward distance in the stream's slots, which a bidirectional
    canvas over a frozen prefix places otherwise: a layer that is not causal refuses it as it is built,
    where the causal one builds."""
    x = jnp.zeros((ROWS, LENGTH, FEATURES), jnp.float32)
    causal = _layer()
    causal.init(jax.random.key(0), x)
    canvas = causal.clone(ctx=dataclasses.replace(causal.ctx, causal=False))
    with pytest.raises(ValueError):
        canvas.init(jax.random.key(0), x)
