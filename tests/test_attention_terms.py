"""Attention input-conditioned terms (`dew.nn.attention_terms`), native band biases (`BandBias`, `Kind.BAND`),
and per-query projected sinks streaming."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import kept, traced_attention_terms
from flax import linen as nn
from jax.core import ShapedArray
from model_support import attending, decode_through, prefixes_forward
from reference_error import assert_as_exact, equations, with_gradients

from dew.nn import programs
from dew.nn.attention import BandBias, scaled_dot_product_attention
from dew.nn.attention_terms import QKClip, RelativeBias, clipped, relative_band, relative_logits
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.kernels import generation
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import CausalSelfAttention

FEATURES, HEADS, KV_HEADS, WIDTH, ROWS, LENGTH = 16, 4, 2, 8, 2, 9
BANDED = 1536
BAND_QUERIES = 160
SEEDS = 8
TERMS = {"qk_clip": QKClip(1.5), "temperature_tuning": (4.0, 0.5), "temperature_form": "log_ratio",
         "relative_bias": RelativeBias(rank=3, extent=5, clip=2.0, temperature=True), "projected_sinks": True}


def _layer(dtype=jnp.float32, max_seq_len: int = 16) -> CausalSelfAttention:
    return CausalSelfAttention(MixerContext(
        emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=WIDTH,
        max_seq_len=max_seq_len, qk_norm=False, dtype=dtype), nope=True, **TERMS)


def _weights(layer, inputs):
    return jax.eval_shape(lambda x: nn.unbox(layer.init(jax.random.key(0), x)), inputs)


def _draw_weights(rng, shapes):
    return jax.tree.map(lambda spec: rng.normal(scale=0.5, size=spec.shape).astype(spec.dtype), shapes)


def _clip(x, threshold, scale=None):
    x = x if scale is None else x * scale
    return x * jnp.minimum(threshold / (jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-6), 1)


def _by_hand(dtype):
    def run(variables, x):
        p = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype), variables["params"])
        x = jnp.asarray(x, dtype)
        q = (x @ p["q_proj"]["kernel"]).reshape(ROWS, LENGTH, HEADS, WIDTH)
        k = (x @ p["k_proj"]["kernel"]).reshape(ROWS, LENGTH, KV_HEADS, WIDTH)
        v = (x @ p["v_proj"]["kernel"]).reshape(ROWS, LENGTH, KV_HEADS, WIDTH)
        q, k = _clip(q, 1.5, p["q_clip_scale"]), _clip(k, 1.5)
        tuned = 1 + 0.5 * jnp.log(jnp.maximum((jnp.arange(LENGTH, dtype=dtype) + 1) / 4, 1))
        q = q * tuned[None, :, None, None]
        states = _clip((x @ p["relative"]["kernel"]).reshape(ROWS, LENGTH, HEADS, 3),
                       2.0, p["relative_scale"]) * tuned[None, :, None, None]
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
        return jnp.einsum("bhqk,bkhd->bqhd", weights, v).reshape(ROWS, LENGTH, -1) @ p["o_proj"]["kernel"]

    return jax.jit(run)


def test_an_attention_layers_own_terms_are_their_formulas():
    """Layer with QKClip, log-ratio temperature, RelativeBias, and projected sinks holds Check 1."""
    layer = _layer()
    x_shape = jax.ShapeDtypeStruct((ROWS, LENGTH, FEATURES), jnp.float32)
    param_shapes = _weights(layer, x_shape)

    def draw(seed):
        rng = np.random.default_rng([0xA771, seed])
        x = rng.normal(size=(ROWS, LENGTH, FEATURES)).astype(np.float32)
        return _draw_weights(rng, param_shapes), x

    kernels = ("reference", "rime")
    runs = {implementation: attending(implementation)(jax.jit(layer.apply))
            for implementation in kernels}
    ref_fp32, ref_fp64 = _by_hand(jnp.float32), _by_hand(jnp.float64)
    assert_as_exact(lambda params, x: {kernel: fn(params, x) for kernel, fn in runs.items()},
                    lambda params, x: dict.fromkeys(kernels, ref_fp32(params, x)), draw,
                    "an attention layer's own terms on reference and rime", seeds=SEEDS,
                    truth_fn=lambda params, x: dict.fromkeys(kernels, ref_fp64(params, x)))


def test_attention_terms_validation_clip_derivatives_and_relative_band_contracts():
    """Config conflicts, `clipped` zero/tie/2nd derivatives, and `relative_bias` slot/band/empty contracts."""
    layer = _layer()
    x = jax.ShapeDtypeStruct((ROWS, LENGTH, FEATURES), jnp.float32)
    for incompatible in ({"qk_norm": True}, {"attention_sinks": True}, {"causal": False}):
        with pytest.raises(ValueError):
            _weights(layer.clone(ctx=dataclasses.replace(layer.ctx, **incompatible)), x)
    with pytest.raises(ValueError):
        QKClip(0.0)

    # `clipped` zero-head VJP + tie and 2nd derivative.
    x_zero = jnp.zeros((2, 3, 8), jnp.float32).at[1].set(5.0)
    cot = jnp.arange(48, dtype=jnp.float32).reshape(2, 3, 8)
    (grad_zero,) = jax.vjp(lambda x: clipped(x, 4.0, 1e-6), x_zero)[1](cot)
    np.testing.assert_array_equal(np.asarray(grad_zero[0]), np.asarray(cot[0]))
    assert bool(jnp.all(jnp.isfinite(grad_zero)))
    assert float(jax.grad(lambda v: clipped(v[None], 2.0, 1.0)[0])(jnp.float32(1.0))) == 0.75
    assert float(jax.grad(jax.grad(lambda v: clipped(v[None], 1.0, 1.0)[0]))(jnp.float32(1.0))) == -0.25

    # A pairwise mask fixes the relative offsets even when absolute key positions move.
    params = _draw_weights(np.random.default_rng(0xA772), _weights(layer, x))
    x = np.random.default_rng(0xA772).normal(size=x.shape).astype(x.dtype)
    causal = jnp.broadcast_to(jnp.tril(jnp.ones((LENGTH, LENGTH), bool)), (ROWS, LENGTH, LENGTH))
    places = jnp.broadcast_to(jnp.arange(LENGTH) + 100, (ROWS, LENGTH))

    @jax.jit
    def runs(p, hidden, shifted):
        def run(key_positions):
            metadata = AttentionMetadata(pairwise_mask=causal, key_positions=key_positions)
            return layer.apply(p, hidden, MixerCall(metadata))
        return run(shifted), run(None)

    with generation.chosen(attention="reference"):
        np.testing.assert_array_equal(*runs(params, x, places))

    # `relative_band.dense` equals `relative_logits` wherever a row's padding lies among its queries (a share
    # of them, and each row's first), its band holds each query's keys within its extent and a padding
    # query's none, it stages nothing wider than the band, and it handles empties.
    for extent, offset, padding in ((1, 0, 0), (5, 37, 0.5), (300, [0, 1000], 0), (1024, 1, 0.1)):
        brng = np.random.default_rng([0x13138, extent])
        starts = np.broadcast_to(np.asarray(offset, np.int32), (2,))
        keys = BAND_QUERIES + int(starts.max())
        states = jnp.asarray(brng.integers(-3, 4, (2, BAND_QUERIES, 2, 3)), jnp.float32)
        bank = jnp.asarray(brng.integers(-3, 4, (3, extent)), jnp.float32)
        real = brng.random((2, BAND_QUERIES)) >= padding
        real[:, :int(padding * BAND_QUERIES)] = False
        pos = np.where(real, starts[:, None] + np.cumsum(real, axis=1) - 1, -1).astype(np.int32)
        written = [np.moveaxis(np.asarray(jax.jit(formed)(states, bank, pos)), 1, 2)[real] for formed in (
            lambda s, b, p, k=keys: relative_band(s, b, p).dense(k),
            lambda s, b, p, k=keys: relative_logits(s, b, p, jnp.arange(k)))]
        np.testing.assert_array_equal(*written)
        origins = relative_band(states, bank, pos).origins
        dist = pos[:, :, None] - np.arange(keys)[None, None, :]
        ones = BandBias(jnp.ones((1, 1, BAND_QUERIES, extent), jnp.float32), origins)
        held = np.asarray(ones.dense(keys))[:, 0]
        np.testing.assert_array_equal(held, real[..., None] & (dist >= 0) & (dist < extent))

    first = np.arange(BAND_QUERIES, dtype=np.int32)[None]
    traced = jax.make_jaxpr(lambda s, b: relative_band(s, b, first).values)(
        jax.ShapeDtypeStruct((1, BAND_QUERIES, 2, 3), jnp.float32),
        jax.ShapeDtypeStruct((3, 64), jnp.float32)).jaxpr
    sizes = [np.prod(getattr(var.aval, "shape", ())) for eq in equations(traced, prune=programs.opaque)
             for var in eq.outvars]
    assert max(sizes) <= 2 * BAND_QUERIES * 64, sizes

    empty_s, empty_b = jnp.zeros((2, 0, 3, 4), jnp.float32), jnp.zeros((4, 5), jnp.float32)
    assert relative_band(empty_s, empty_b, jnp.zeros((2, 0), jnp.int32)).dense(16).shape == relative_logits(
        empty_s, empty_b, np.arange(0), np.arange(16)).shape
    rowless = BandBias(jnp.zeros((0, 3, 7, 5), jnp.float32), jnp.zeros((0, 7), jnp.int32))
    assert rowless.dense(16).shape == (0, 3, 7, 16)


def test_a_layer_scored_at_its_indices_biases_through_a_band_as_it_does_written_out():
    """Rime's route streams `relative_band` without `[B, H, Q, K]`, a whole call's or a cached one's, whose
    pieces are padded and holed; forced reference stages dense. Its bank 4 by 64: the shared 3 by 5 bank's 15
    gradients sit at float32's last rounding in both arms, whose ratio took 256 seeds to resolve (`seeds_for`;
    row 16856: Inconclusive at 40), this one's 8."""
    from dew.layout import coordinates

    spec = dataclasses.replace(TERMS["relative_bias"], rank=4, extent=64)
    layer = _layer(max_seq_len=BANDED).clone(relative_bias=spec)
    coords = coordinates((1, BANDED), positions=jnp.arange(BANDED)[None])
    stated = MixerCall(AttentionMetadata(coordinates=coords))
    x_shape = jax.ShapeDtypeStruct((1, BANDED, FEATURES), jnp.float32)
    param_shapes = _weights(layer, x_shape)

    def draw(seed):
        rng = np.random.default_rng([0xBA4D, seed])
        x = rng.normal(size=(1, BANDED, FEATURES)).astype(np.float32)
        return _draw_weights(rng, param_shapes), x

    def stepped(net, call):
        def summed(p, x):
            out = net.apply(p, x, call)
            return jnp.sum(out ** 2), out

        step = jax.jit(jax.value_and_grad(summed, argnums=(0, 1), has_aux=True))
        return lambda p, x: {"out": (found := step(p, x))[0][1], "grads": found[1]}

    # The row in two cached calls: its last tokens past padding at the piece's start, with a hole among them.
    cut, real = 1024, np.ones((1, BANDED), bool)
    real[0, cut:cut + 40] = real[0, cut + 100] = False

    def cached(net):
        def drawn(p, x):
            pieces, held = [], {}
            for piece in (slice(0, cut), slice(cut, BANDED)):
                laid = AttentionMetadata(coordinates=coordinates(valid=jnp.asarray(real[:, piece])))
                out, held = net.apply({**p, **held}, x[:, piece], MixerCall(laid, decode=True),
                                      mutable=["cache"])
                pieces.append(out)
            return jnp.concatenate(pieces, axis=1)[0][np.flatnonzero(real[0])]

        return drawn

    def staged(call) -> set:
        run = cached(layer) if call is None else lambda p, x: layer.apply(p, x, call)
        program = jax.make_jaxpr(run)(param_shapes, x_shape)
        return {var.aval.shape for eqn in equations(program.jaxpr) for var in eqn.outvars
                if isinstance(var.aval, ShapedArray) and jnp.issubdtype(var.aval.dtype, jnp.floating)}

    quadratic = (1, HEADS, BANDED, BANDED)
    with generation.chosen(attention="rime"):
        assert quadratic not in staged(MixerCall()) and quadratic in staged(stated)
        assert not staged(None) & {(1, HEADS, queries, BANDED) for queries in (cut, BANDED - cut)}
    with generation.chosen(attention="reference"):
        assert quadratic in staged(MixerCall())

    wide = layer.clone(ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    assert_as_exact(attending("rime")(stepped(layer, MixerCall())),
                    attending("rime")(stepped(layer, stated)), draw, "a relative bias as a band",
                    seeds=SEEDS, truth_fn=attending("reference")(stepped(wide, stated)))
    assert_as_exact(attending("rime")(jax.jit(cached(layer))),
                    attending("reference")(jax.jit(cached(layer))), draw, "a cached relative bias as a band",
                    seeds=SEEDS, truth_fn=attending("reference")(jax.jit(cached(wide))))


def _decode_draws(params, length: int, salt: int):
    """A decode test's draws (`assert_as_exact`'s `draw`): `params`' weights and `length` tokens of inputs a
    seed, `salt` keeping each test's draws its own."""
    def draw(seed):
        rng = np.random.default_rng([salt, seed])
        return _draw_weights(rng, params), rng.normal(size=(ROWS, length, FEATURES)).astype(np.float32)

    return draw


@pytest.mark.parametrize(("extent", "capacity"), [(24, 2048), (96, 64)],
                         ids=["a wider cache", "a wider extent"])
def test_a_relative_bias_layer_decodes_each_step_through_its_band_on_rime(extent, capacity):
    """A cached step uses the bias band at its slot and matches each whole prefix, the band as wide as the
    bias reaches (`RelativeBias.extent`), or as the cache where its rows hold fewer slots."""
    spec = dataclasses.replace(TERMS["relative_bias"], rank=4, extent=extent)
    prefill, length = 37, 42
    layer = CausalSelfAttention(MixerContext(
        emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=WIDTH, max_seq_len=capacity,
        qk_norm=False, dtype=jnp.float32), nope=True, relative_bias=spec)
    prompt = jax.ShapeDtypeStruct((ROWS, prefill, FEATURES), jnp.float32)
    token = jax.ShapeDtypeStruct((ROWS, 1, FEATURES), jnp.float32)
    params = _weights(layer, prompt)

    draw = _decode_draws(params, length, 0x19820)

    def decoded(variables, x):
        return decode_through(layer, variables, x, prefill)[0]

    def step(variables, x):
        return layer.apply(variables, x, MixerCall(decode=True), mutable=["cache"])

    with generation.chosen(attention="rime"):
        _, opened = jax.eval_shape(step, params, token)
        _, wrote = jax.eval_shape(step, {**params, **opened}, prompt)
        program = jax.make_jaxpr(step)({**params, **wrote}, token)
    staged = {var.aval.shape for eqn in equations(program.jaxpr) for var in eqn.outvars
              if isinstance(var.aval, ShapedArray)}
    assert (ROWS, HEADS, 1, min(extent, capacity)) in staged
    assert not {(ROWS, HEADS, 1, max(extent, capacity)), (ROWS, 1, 1, max(extent, capacity))} & staged, staged
    _paged_band_steps(spec if extent < capacity else dataclasses.replace(spec, extent=2048))
    wide = layer.clone(ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    assert_as_exact(attending("rime")(jax.jit(decoded)),
                    attending("reference")(prefixes_forward(layer, prefill)),
                    draw, "a relative bias decoded through its band", seeds=SEEDS,
                    truth_fn=attending("reference")(jax.jit(wide.apply)))


@pytest.mark.parametrize("form", ["fast", "accurate"])
def test_a_bf16_relative_bias_layer_decodes_through_its_band_as_its_prefixes_compute(form):
    """Row 20922: a bf16 layer over a single-document cache (`KVCache(documents=False)`, whose steps read
    their keys by a work list) decoded step by step on Rime's routes, interpreted off a GPU (each launch's
    composite meaning, `generation_support.rime_routes`), takes the listed band, bf16 in the run's fast forms
    and fp32 in its accurate ones (`attention_rime.band_dtype`), and computes each step as the reference
    computes each whole prefix in the same forms, against their float64 truth."""
    from generation_support import rime_routes

    from dew.nn.kv_cache import KVCache
    from dew.nn.numerics import Numerics

    spec = dataclasses.replace(TERMS["relative_bias"], rank=4, extent=24)
    prefill, length, capacity = 37, 42, 2048
    layer = CausalSelfAttention(MixerContext(
        emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=WIDTH, max_seq_len=capacity,
        qk_norm=False, dtype=jnp.bfloat16, kv_cache=KVCache(documents=False)), nope=True, relative_bias=spec)
    prompt = jax.ShapeDtypeStruct((ROWS, prefill, FEATURES), jnp.bfloat16)
    token = jax.ShapeDtypeStruct((ROWS, 1, FEATURES), jnp.bfloat16)
    params = _weights(layer, prompt)
    forms = Numerics(forms=form)

    def step(variables, x):
        return layer.apply(variables, x, MixerCall(decode=True), mutable=["cache"])

    # The listed band taken: a step's band staged at the bias's extent in the form's dtype, no dense bias.
    with rime_routes("sm90"), generation.chosen(attention="rime"), generation.run_precision(forms):
        _, opened = jax.eval_shape(step, params, token)
        _, wrote = jax.eval_shape(step, {**params, **opened}, prompt)
        program = jax.make_jaxpr(step)({**params, **wrote}, token)
    staged = {(var.aval.shape, var.aval.dtype) for eqn in equations(program.jaxpr) for var in eqn.outvars
              if isinstance(var.aval, ShapedArray)}
    band = jnp.dtype(jnp.bfloat16 if form == "fast" else jnp.float32)
    assert ((ROWS, HEADS, 1, spec.extent), band) in staged, staged
    assert not any(shape[-1:] == (capacity,) and len(shape) == 4 for shape, _ in staged), staged

    draw = _decode_draws(params, length, 0x20922)

    def decoded(variables, x):
        with rime_routes("sm90"), generation.run_precision(forms):
            return decode_through(layer, variables, x, prefill)[0]

    def prefixes(variables, x):
        with generation.run_precision(forms):
            return prefixes_forward(layer, prefill)(variables, x)

    wide = layer.clone(ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    assert_as_exact(attending("rime")(jax.jit(decoded)), attending("reference")(prefixes), draw,
                    f"a bf16 relative bias decoded through its band, {form}", seeds=SEEDS,
                    truth_fn=attending("reference")(jax.jit(wide.apply)))


def test_a_windowed_relative_bias_layer_decodes_through_a_band_as_wide_as_its_window():
    """Row 21543: a bf16 layer whose window (16 keys) reaches less far than its bias (96 places) over a cache
    of 2048 slots, decoded step by step as one work list (`KVCache(documents=False)`, a 16-bit query's) on
    Rime's routes interpreted off a GPU, scores its band over its window's columns alone, as its paged
    steps' launches read it, never its extent's or its slots', and computes each step as the reference
    computes each whole windowed prefix, against their float64 truth."""
    from generation_support import rime_routes

    from dew.nn.kv_cache import KVCache

    spec = dataclasses.replace(TERMS["relative_bias"], rank=4, extent=96)
    prefill, length, capacity, window = 37, 42, 2048, 16
    layer = CausalSelfAttention(MixerContext(
        emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=WIDTH, max_seq_len=capacity,
        qk_norm=False, dtype=jnp.bfloat16, sliding_window=window, kv_cache=KVCache(documents=False)),
        nope=True, relative_bias=spec)
    prompt = jax.ShapeDtypeStruct((ROWS, prefill, FEATURES), jnp.bfloat16)
    token = jax.ShapeDtypeStruct((ROWS, 1, FEATURES), jnp.bfloat16)
    params = _weights(layer, prompt)

    def step(variables, x):
        return layer.apply(variables, x, MixerCall(decode=True), mutable=["cache"])

    with rime_routes("sm90"), generation.chosen(attention="rime"):
        _, opened = jax.eval_shape(step, params, token)
        _, wrote = jax.eval_shape(step, {**params, **opened}, prompt)
        program = jax.make_jaxpr(step)({**params, **wrote}, token)
    staged = {var.aval.shape for eqn in equations(program.jaxpr) for var in eqn.outvars
              if isinstance(var.aval, ShapedArray)}
    assert (ROWS, HEADS, 1, window) in staged, staged
    assert not any(len(shape) == 4 and shape[-1] in (spec.extent, capacity) for shape in staged), staged
    _paged_band_steps(dataclasses.replace(spec, extent=1024), window=128)

    draw = _decode_draws(params, length, 0x21543)

    def decoded(variables, x):
        with rime_routes("sm90"):
            return decode_through(layer, variables, x, prefill)[0]

    wide = layer.clone(ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    assert_as_exact(attending("rime")(jax.jit(decoded)),
                    attending("reference")(prefixes_forward(layer, prefill)), draw,
                    "a windowed relative bias decoded through its band", seeds=SEEDS,
                    truth_fn=attending("reference")(jax.jit(wide.apply)))


def _paged_band_steps(spec, window: int | None = None):
    """Both an admitting prompt and a single subsequent token read the page table and band, a bf16 layer's
    band in bf16 in the fast forms and in fp32 in the accurate ones (`attention_rime.band_dtype`), over as
    many columns as a query reads: the bias's extent, the cache's slots or the layer's `window`."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kv_cache import KVCache
    from dew.nn.numerics import Numerics

    ctx = MixerContext(emb_features=128, num_heads=8, num_kv_heads=2, head_dim=64, max_seq_len=1024,
                       qk_norm=False, dtype=jnp.bfloat16, sliding_window=window,
                       kv_cache=KVCache(page_size=64, documents=False))
    width = min(spec.extent, ctx.max_seq_len, *(() if window is None else (window,)))
    layer = CausalSelfAttention(ctx, nope=True, relative_bias=spec)

    def step(variables, x):
        return layer.apply(variables, x, MixerCall(decode=True), mutable=["cache"])

    token = jax.ShapeDtypeStruct((2, 1, 128), jnp.bfloat16)
    params = _weights(layer, token)
    _, opened = jax.eval_shape(step, params, token)
    for queries, form in ((1, "fast"), (4, "fast"), (1, "accurate")):
        x = jax.ShapeDtypeStruct((2, queries, 128), jnp.bfloat16)
        with generation.run_precision(Numerics(forms=form)):
            lowered = lowered_for(step, ({**params, **opened}, x), "sm90")
        walks = [call for call in kernel_calls(lowered)
                 if call.name in ("attention_decode_direct", "attention_decode_split_kv")]
        walk, = walks
        band = "bf16" if form == "fast" else "f32"
        assert ((2, 8, queries, width), band) in walk.signature[0], walk
        assert (2, 16) in walk.operands
        lowered.compile()


_BAND_CASES = {
    "sliding": {"causal": True, "window": 300, "extent": 300},
    "full": {"causal": False, "extent": 300},
    "rows-apart": {"causal": True, "extent": 1024, "offset": (0, 2048), "shared": True},
    "cached": {"causal": False, "extent": 300, "offset": (1000, 1700)},
}


@pytest.mark.parametrize("case", sorted(_BAND_CASES))
def test_a_band_bias_on_rime_is_on_par_with_its_dense_bias_on_the_reference_path(case):
    """Compare bias values and every gradient across sliding windows, shared offsets
    and a short cached block with a distinct first slot per row."""
    cached = case == "cached"
    queries, keys = (6, 2048) if cached else (1024, 1024)
    heads, kv_heads, width_d = 4, 2, 32
    opts = _BAND_CASES[case]
    extent, causal, window = opts["extent"], opts["causal"], opts.get("window")
    first = jnp.broadcast_to(jnp.asarray(opts.get("offset", 0), jnp.int32), (2,))
    rows = 1 if opts.get("shared") else 2
    origins = first[:, None] + jnp.arange(queries, dtype=jnp.int32) - (extent - 1)
    at = origins[:, None, :, None] + jnp.arange(extent, dtype=jnp.int32)
    inside, clipped_at = (at >= 0) & (at < keys), jnp.clip(at, 0, keys - 1)
    keep = kept(queries, keys, causal=causal, sliding_window=window)

    @jax.jit
    def terms(q, k, v, vals, dout):
        dense = BandBias(vals, origins).dense(keys)
        out, dq, dk, dv, b_grad = traced_attention_terms(q, k, v, dout, keep, bias=dense)
        read = jnp.where(inside, jnp.take_along_axis(
            b_grad, jnp.broadcast_to(clipped_at, (*b_grad.shape[:-1], extent)), axis=-1), 0.0)
        return out, dq, dk, dv, read.sum(axis=0, keepdims=True) if rows == 1 else read

    def drawn(seed):
        rng = np.random.default_rng([0x19820 if cached else 0x13138, seed])

        def draw(length, n):
            return rng.standard_normal((2, length, n, width_d), dtype=np.float32).astype(jnp.bfloat16)

        q, k, v = draw(queries, heads), draw(keys, kv_heads), draw(keys, kv_heads)
        cot = None if cached else draw(queries, heads)
        vals = np.float32(0.5) * rng.standard_normal((rows, heads, queries, extent), dtype=np.float32)
        return q, k, v, vals, draw(queries, heads) if cot is None else cot

    def attended(implementation):
        def call(q, k, v, vals):
            bias = BandBias(vals, origins)
            return scaled_dot_product_attention(
                q, k, v, bias=bias.dense(keys) if implementation == "reference" else bias,
                causal=causal, sliding_window=window, implementation=implementation)

        return with_gradients(call)

    assert_as_exact(jax.jit(attended("rime")), jax.jit(attended("reference")), drawn,
                    f"a {case} band of extent {extent} on Rime's attention", seeds=SEEDS,
                    terms=None if cached else terms)
