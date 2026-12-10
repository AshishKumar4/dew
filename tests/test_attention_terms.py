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


def _clip(x, threshold, scale=None):
    x = x if scale is None else x * scale
    return x * jnp.minimum(threshold / (jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-6), 1)


def _by_hand(dtype):
    """The layer's formula in `dtype`: queries scaled and clipped, keys clipped, each query and its
    relative states tuned by `1 + 0.5 log(max((p + 1) / 4, 1))`, the relative states against the bank at
    each query's distance from each key (zero outside [0, 5)), causal softmax of `q k / sqrt(d) + bias`
    beside each query's sink logit `x @ sink_proj`, the sink weighing no value."""
    def run(variables, x):
        p = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype), variables["params"])
        x = jnp.asarray(x, dtype)
        q = (x @ p["q_proj"]["kernel"]).reshape(ROWS, LENGTH, HEADS, WIDTH)
        k = (x @ p["k_proj"]["kernel"]).reshape(ROWS, LENGTH, KV_HEADS, WIDTH)
        v = (x @ p["v_proj"]["kernel"]).reshape(ROWS, LENGTH, KV_HEADS, WIDTH)
        q, k = _clip(q, 1.5, p["q_clip_scale"]), _clip(k, 1.5)
        tuned = 1 + 0.5 * jnp.log(jnp.maximum((jnp.arange(LENGTH, dtype=dtype) + 1) / 4, 1))
        q = q * tuned[None, :, None, None]
        states = (x @ p["relative"]["kernel"]).reshape(ROWS, LENGTH, HEADS, 3)
        states = _clip(states, 2.0, p["relative_scale"]) * tuned[None, :, None, None]
        profile = jnp.einsum("bqhr,re->bhqe", states, p["relative_bank"])
        distance = jnp.arange(LENGTH)[:, None] - jnp.arange(LENGTH)[None, :]
        bias = jnp.where((distance >= 0) & (distance < 5),
                         jnp.take_along_axis(profile, jnp.broadcast_to(jnp.clip(distance, 0, 4),
                                                                       (ROWS, HEADS, LENGTH, LENGTH)), -1), 0)
        k, v = (jnp.repeat(each, HEADS // KV_HEADS, axis=2) for each in (k, v))
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) / jnp.sqrt(jnp.asarray(WIDTH, dtype)) + bias
        logits = jnp.where(distance >= 0, logits, -jnp.inf)
        sinks = jnp.swapaxes(x @ p["sink_proj"]["kernel"], 1, 2)[..., None]
        weights = jax.nn.softmax(jnp.concatenate([logits, sinks], axis=-1), -1)[..., :-1]
        out = jnp.einsum("bhqk,bkhd->bqhd", weights, v).reshape(ROWS, LENGTH, -1)
        return out @ p["o_proj"]["kernel"]
    return jax.jit(run)


def test_an_attention_layers_own_terms_are_their_formulas():
    """A layer clipping its heads, tuning its queries' temperature by the log of their places' ratio,
    biasing its logits by its relative states read at each key's distance and weighing each query's own
    sink: its output, on the portable softmax and on the template (its sinks the initial state), on par
    with the formula written here (`_by_hand`, check 1 against it in float64), every parameter drawn off
    its init, the relative bank among them (rows 12933, 12934)."""
    layer = _layer()
    x_shape = jax.ShapeDtypeStruct((ROWS, LENGTH, FEATURES), jnp.float32)
    param_shapes = jax.eval_shape(lambda key, x: nn.unbox(layer.init(key, x)), jax.random.key(0), x_shape)

    def draw(seed):
        rng = np.random.default_rng([0xA771, seed])
        x = rng.normal(size=(ROWS, LENGTH, FEATURES)).astype(np.float32)
        params = jax.tree.map(lambda leaf: jnp.asarray(rng.normal(scale=0.5, size=leaf.shape), leaf.dtype),
                              param_shapes)
        return params, x

    kernels = ("reference", "template")
    runs = {kernel: attending(kernel)(jax.jit(layer.apply)) for kernel in kernels}
    ref_fp32, ref_fp64 = _by_hand(jnp.float32), _by_hand(jnp.float64)
    assert_as_exact(lambda params, x: {kernel: fn(params, x) for kernel, fn in runs.items()},
                    lambda params, x: dict.fromkeys(kernels, ref_fp32(params, x)), draw,
                    "an attention layer's own terms on reference and template", seeds=SEEDS["terms"],
                    truth_fn=lambda params, x: dict.fromkeys(kernels, ref_fp64(params, x)))


def test_a_clip_stands_in_for_a_head_norm():
    """A layer bounds its heads by a clip or by a norm, not both."""
    context = MixerContext(emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=WIDTH,
                           max_seq_len=16, qk_norm=True)
    layer = CausalSelfAttention(context, nope=True, qk_clip=QKClip(1.5))
    with pytest.raises(ValueError):
        layer.init(jax.random.key(0), jnp.zeros((1, 4, FEATURES)))
    with pytest.raises(ValueError):
        dataclasses.replace(QKClip(1.5), threshold=0.0)


def test_a_layers_sinks_are_a_heads_or_each_querys_own():
    """A layer takes a head's static sinks or each query's projected own, not both."""
    context = MixerContext(emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=WIDTH,
                           max_seq_len=16, qk_norm=False, attention_sinks=True)
    layer = CausalSelfAttention(context, nope=True, projected_sinks=True)
    with pytest.raises(ValueError):
        layer.init(jax.random.key(0), jnp.zeros((1, 4, FEATURES)))


def test_a_zero_head_passes_its_gradient_through_the_clip():
    """A head of zeros lies in the clip's constant region: its gradient is the cotangent itself, where the
    square root of its zero length would make it NaN."""
    from dew.nn.attention_terms import clipped

    x = jnp.zeros((2, 3, 8), jnp.float32).at[1].set(5.0)
    cotangent = jnp.arange(48, dtype=jnp.float32).reshape(2, 3, 8)
    _, pull = jax.vjp(lambda x: clipped(x, 4.0, 1e-6), x)
    (gradient,) = pull(cotangent)
    np.testing.assert_array_equal(np.asarray(gradient[0]), np.asarray(cotangent[0]))
    assert bool(jnp.all(jnp.isfinite(gradient)))


def test_an_ordinary_heads_clip_differentiates_as_its_formula():
    """A head whose squares sum in range clips by its formula as written, so JAX differentiates it: at the
    tie `|x| + eps = threshold` (`[1]`, eps 1, threshold 2) its derivative is `min`'s half, `3/4`; clipped
    (`[1]`, eps 1, threshold 1: `x / (x + 1)`), its second derivative `-1/4`."""
    from dew.nn.attention_terms import clipped

    def clip(threshold):
        return lambda value: clipped(value[None], threshold, 1.0)[0]

    assert float(jax.grad(clip(2.0))(jnp.float32(1.0))) == 0.75
    assert float(jax.grad(jax.grad(clip(1.0)))(jnp.float32(1.0))) == -0.25


@attending("reference")
def test_a_relative_bias_reads_its_tokens_slots_whatever_places_its_visibility_counts():
    """A layer scored over a causal pairwise mask, its keys' visibility places stated from 100 on
    (`attention_key_positions`, which a windowless layer's visibility does not read), computes what the same
    call with no places stated does: its relative bias reads its tokens' slots on both sides, as
    transformers' does (`get_relative_distance`)."""
    from dew.nn.inputs import AttentionMetadata, MixerCall

    layer = _layer()
    rng = np.random.default_rng(0xA772)
    x = jnp.asarray(rng.normal(size=(ROWS, LENGTH, FEATURES)), jnp.float32)
    param_shapes = jax.eval_shape(lambda key, inp: nn.unbox(layer.init(key, inp)), jax.random.key(0), x)
    params = jax.tree.map(lambda leaf: jnp.asarray(rng.normal(scale=0.5, size=leaf.shape), leaf.dtype),
                          param_shapes)
    causal = jnp.broadcast_to(jnp.tril(jnp.ones((LENGTH, LENGTH), bool)), (ROWS, LENGTH, LENGTH))
    places = jnp.broadcast_to(jnp.arange(LENGTH) + 100, (ROWS, LENGTH))

    def run(key_positions):
        call = MixerCall(AttentionMetadata(pairwise_mask=causal, key_positions=key_positions))
        return np.asarray(attending("reference")(jax.jit(lambda params, x: layer.apply(params, x, call)))(
            params, x))
    np.testing.assert_array_equal(run(places), run(None))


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

    x_shape = jax.ShapeDtypeStruct((1, BANDED, FEATURES), jnp.float32)
    param_shapes = jax.eval_shape(lambda key, x: nn.unbox(layer.init(key, x)), jax.random.key(0), x_shape)

    def draw(seed):
        rng = np.random.default_rng([0xBA4D, seed])
        x = rng.normal(size=(1, BANDED, FEATURES)).astype(np.float32)
        params = jax.tree.map(lambda leaf: jnp.asarray(rng.normal(scale=0.5, size=leaf.shape), leaf.dtype),
                              param_shapes)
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
        program = jax.make_jaxpr(lambda params, x: layer.apply(params, x, call))(param_shapes, x_shape)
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


BAND_QUERIES = 1600
"""A band's queries in its tests: past two of its groups (`template.BAND_GROUP`), so three origins."""


@pytest.mark.parametrize("extent, offset", [(1, 0), (5, 37), (300, [0, 1000]), (1024, 1)],
                         ids=["one", "five-chunked", "rows-apart", "inkling"])
def test_a_relative_band_holds_the_relative_bias_it_writes_out(extent, offset):
    """Row 13138: an input-conditioned relative bias as a band (`relative_band`), written out over the call's
    keys (`BandBias.dense`), is the bias `relative_logits` forms over every query and key, at a prefill from
    the first key, at a chunk's (`offset` its first place) and at rows a chunk apart, over three of the
    band's query groups, integer states and bank so either's sums are exact; and its every key within
    `extent - 1` before a query's place through its place lies in the query's band."""
    from dew.nn.attention import BandBias
    from dew.nn.attention_terms import relative_band, relative_logits
    from dew.nn.kernels.templates import band as template

    rng = np.random.default_rng([0x13138, extent])
    rows, heads, rank = 2, 2, 3
    starts = np.broadcast_to(np.asarray(offset, np.int32), (rows,))
    keys = BAND_QUERIES + int(starts.max())
    states = jnp.asarray(rng.integers(-3, 4, (rows, BAND_QUERIES, heads, rank)), jnp.float32)
    bank = jnp.asarray(rng.integers(-3, 4, (rank, extent)), jnp.float32)
    offsets = jnp.asarray(offset, jnp.int32)
    places = starts[:, None] + np.arange(BAND_QUERIES)[None, :]
    dense_band = jax.jit(lambda s, b, o: relative_band(s, b, o).dense(keys))(states, bank, offsets)
    dense_ref = jax.jit(lambda s, b: relative_logits(s, b, places, jnp.arange(keys)))(states, bank)
    np.testing.assert_array_equal(np.asarray(dense_band), np.asarray(dense_ref))
    ones = BandBias(jnp.ones((1, 1, BAND_QUERIES, template.band_width(extent)), jnp.float32),
                    offsets, extent)
    distance = places[:, :, None] - np.arange(keys)[None, None, :]
    held = np.broadcast_to(np.asarray(jax.jit(lambda b: b.dense(keys))(ones))[:, 0], distance.shape)
    assert (held[(distance >= 0) & (distance < extent)] == 1).all()


def test_a_relative_band_holds_a_groups_products_at_a_time():
    """Row 13138: a relative band (`relative_band`) forms each query group's products against the bank and
    reads them into the band, never every query's at once beside it: no array of its program holds the
    call's `[Q, extent]` products (an Inkling 2 prefill's 32768 queries', 3.2 GiB a layer)."""
    from reference_error import equations

    from dew.nn import programs
    from dew.nn.attention_terms import relative_band
    from dew.nn.kernels.templates import band as template

    extent = 64
    states = jax.ShapeDtypeStruct((1, BAND_QUERIES, 2, 3), jnp.float32)
    bank = jax.ShapeDtypeStruct((3, extent), jnp.float32)
    traced = jax.make_jaxpr(lambda s, b: relative_band(s, b, jnp.int32(0)).values)(states, bank).jaxpr
    found = [getattr(var.aval, "shape", ()) for equation in equations(traced, prune=programs.opaque)
             for var in equation.outvars]
    assert any(shape[-2:] == (template.BAND_GROUP, extent) for shape in found), found
    assert not any(shape[-2:] == (BAND_QUERIES, extent) for shape in found)


def test_a_relative_band_of_no_queries_or_rows_is_empty():
    """Row 13138: a relative band (`relative_band`) over no queries, and a band of no rows written out
    (`BandBias.dense`), are empty as `relative_logits`' bias over them is, its other axes theirs."""
    from dew.nn.attention import BandBias
    from dew.nn.attention_terms import relative_band, relative_logits
    from dew.nn.kernels.templates import band as template

    extent, keys = 5, 16
    states = jnp.zeros((2, 0, 3, 4), jnp.float32)
    bank = jnp.zeros((4, extent), jnp.float32)
    band = relative_band(states, bank, jnp.int32(0))
    assert band.dense(keys).shape == relative_logits(states, bank, np.arange(0), np.arange(keys)).shape
    rowless = BandBias(jnp.zeros((0, 3, 7, template.band_width(extent)), jnp.float32), jnp.int32(0), extent)
    assert rowless.dense(keys).shape == (0, 3, 7, keys)
