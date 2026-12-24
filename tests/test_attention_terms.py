"""Attention input-conditioned terms (`dew.nn.attention_terms`), native band biases (`BandBias`, `Kind.BAND`),
and per-query projected sinks streaming."""

import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import kept, traced_attention_terms
from flax import linen as nn
from jax.core import ShapedArray
from model_support import as_stepped, attending, decode_through
from reference_error import assert_as_exact, equations, with_gradients

from dew.nn import programs
from dew.nn.attention import BandBias, scaled_dot_product_attention
from dew.nn.attention_terms import QKClip, RelativeBias, clipped, relative_band, relative_logits
from dew.nn.inputs import AttentionMetadata, MixerCall
from dew.nn.kernels import generation
from dew.nn.kernels.templates import band
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import CausalSelfAttention

FEATURES, HEADS, KV_HEADS, WIDTH, ROWS, LENGTH = 16, 4, 2, 8, 2, 9
BANDED = 1536
BAND_QUERIES = 1600
SEEDS = 8
TERMS = {"qk_clip": QKClip(1.5), "temperature_tuning": (4.0, 0.5), "temperature_form": "log_ratio",
         "relative_bias": RelativeBias(rank=3, extent=5, clip=2.0, temperature=True), "projected_sinks": True}


def _layer(dtype=jnp.float32, max_seq_len: int = 16) -> CausalSelfAttention:
    return CausalSelfAttention(MixerContext(
        emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=WIDTH,
        max_seq_len=max_seq_len, qk_norm=False, dtype=dtype), nope=True, **TERMS)


def _on_rime(fn):
    """`fn` with its attention on Rime's (`attending`), its fp32 products declared as Rime multiplies them,
    TF32 (`attention_kernels.TF32_PRODUCTS`, the suite's run declaring IEEE fp32's): a CPU's decomposition
    multiplies fp32 as the references do."""
    ran = attending("rime")(fn)

    def run(*args):
        with jax.default_matmul_precision("tensorfloat32"):
            return ran(*args)

    return run


@contextlib.contextmanager
def _tracing_on_rime():
    """Within the block, attention traced on Rime's, its fp32 products declared TF32's (`_on_rime`)."""
    with generation.chosen(attention="rime"), jax.default_matmul_precision("tensorfloat32"):
        yield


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
    param_shapes = jax.eval_shape(lambda key, x: nn.unbox(layer.init(key, x)), jax.random.key(0), x_shape)

    def draw(seed):
        rng = np.random.default_rng([0xA771, seed])
        x = rng.normal(size=(ROWS, LENGTH, FEATURES)).astype(np.float32)
        params = jax.tree.map(lambda leaf: jnp.asarray(rng.normal(scale=0.5, size=leaf.shape), leaf.dtype),
                              param_shapes)
        return params, x

    kernels = ("reference", "rime")
    runs = {"reference": attending("reference")(jax.jit(layer.apply)), "rime": _on_rime(jax.jit(layer.apply))}
    ref_fp32, ref_fp64 = _by_hand(jnp.float32), _by_hand(jnp.float64)
    assert_as_exact(lambda params, x: {kernel: fn(params, x) for kernel, fn in runs.items()},
                    lambda params, x: dict.fromkeys(kernels, ref_fp32(params, x)), draw,
                    "an attention layer's own terms on reference and rime", seeds=SEEDS,
                    truth_fn=lambda params, x: dict.fromkeys(kernels, ref_fp64(params, x)))


def test_attention_terms_validation_clip_derivatives_and_relative_band_contracts():
    """Config conflicts, `clipped` zero/tie/2nd derivatives, and `relative_bias` slot/band/empty contracts."""
    with pytest.raises(ValueError):
        CausalSelfAttention(
            MixerContext(emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS,
                         head_dim=WIDTH, max_seq_len=16, qk_norm=True),
            nope=True, qk_clip=QKClip(1.5)).init(jax.random.key(0), jnp.zeros((1, 4, FEATURES)))
    with pytest.raises(ValueError):
        dataclasses.replace(QKClip(1.5), threshold=0.0)
    with pytest.raises(ValueError):
        CausalSelfAttention(
            MixerContext(emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS,
                         head_dim=WIDTH, max_seq_len=16, qk_norm=False, attention_sinks=True),
            nope=True, projected_sinks=True).init(jax.random.key(0), jnp.zeros((1, 4, FEATURES)))

    # `clipped` zero-head VJP + tie and 2nd derivative.
    x_zero = jnp.zeros((2, 3, 8), jnp.float32).at[1].set(5.0)
    cot = jnp.arange(48, dtype=jnp.float32).reshape(2, 3, 8)
    (grad_zero,) = jax.vjp(lambda x: clipped(x, 4.0, 1e-6), x_zero)[1](cot)
    np.testing.assert_array_equal(np.asarray(grad_zero[0]), np.asarray(cot[0]))
    assert bool(jnp.all(jnp.isfinite(grad_zero)))
    assert float(jax.grad(lambda v: clipped(v[None], 2.0, 1.0)[0])(jnp.float32(1.0))) == 0.75
    assert float(jax.grad(jax.grad(lambda v: clipped(v[None], 1.0, 1.0)[0]))(jnp.float32(1.0))) == -0.25

    # Bidirectional layer refuses relative bias; relative bias ignores key_positions shift on pairwise mask.
    layer = _layer()
    x = jnp.asarray(np.random.default_rng(0xA772).normal(size=(ROWS, LENGTH, FEATURES)), jnp.float32)
    layer.init(jax.random.key(0), x)
    with pytest.raises(ValueError):
        layer.clone(ctx=dataclasses.replace(layer.ctx, causal=False)).init(jax.random.key(0), x)
    rng = np.random.default_rng(0xA772)
    p_shapes = jax.eval_shape(lambda key, inp: nn.unbox(layer.init(key, inp)), jax.random.key(0), x)
    params = jax.tree.map(
        lambda leaf: jnp.asarray(rng.normal(scale=0.5, size=leaf.shape), leaf.dtype), p_shapes)
    causal = jnp.broadcast_to(jnp.tril(jnp.ones((LENGTH, LENGTH), bool)), (ROWS, LENGTH, LENGTH))
    places = jnp.broadcast_to(jnp.arange(LENGTH) + 100, (ROWS, LENGTH))

    def run_rel(key_positions):
        call = MixerCall(AttentionMetadata(pairwise_mask=causal, key_positions=key_positions))
        run = attending("reference")(jax.jit(lambda p, inp: layer.apply(p, inp, call)))
        return np.asarray(run(params, x))

    np.testing.assert_array_equal(run_rel(places), run_rel(None))

    # `relative_band.dense` equals `relative_logits` wherever a row's padding lies among its queries (a share
    # of them, and each row's first), groups products per `BAND_GROUP`, and handles empties.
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
        ones = BandBias(jnp.ones((1, 1, BAND_QUERIES, band.band_width(extent)), jnp.float32),
                        band.band_origins(pos, extent), extent)
        dist = pos[:, :, None] - np.arange(keys)[None, None, :]
        held = np.broadcast_to(np.asarray(jax.jit(lambda b, k=keys: b.dense(k))(ones))[:, 0], dist.shape)
        assert (held[real[..., None] & (dist >= 0) & (dist < extent)] == 1).all()

    first = np.arange(BAND_QUERIES, dtype=np.int32)[None]
    traced = jax.make_jaxpr(lambda s, b: relative_band(s, b, first).values)(
        jax.ShapeDtypeStruct((1, BAND_QUERIES, 2, 3), jnp.float32),
        jax.ShapeDtypeStruct((3, 64), jnp.float32)).jaxpr
    shapes = [getattr(var.aval, "shape", ()) for eq in equations(traced, prune=programs.opaque)
              for var in eq.outvars]
    assert any(shape[-2:] == (band.BAND_GROUP, 64) for shape in shapes)
    assert not any(shape[-2:] == (BAND_QUERIES, 64) for shape in shapes)

    empty_s, empty_b = jnp.zeros((2, 0, 3, 4), jnp.float32), jnp.zeros((4, 5), jnp.float32)
    assert relative_band(empty_s, empty_b, jnp.zeros((2, 0), jnp.int32)).dense(16).shape == relative_logits(
        empty_s, empty_b, np.arange(0), np.arange(16)).shape
    rowless = BandBias(jnp.zeros((0, 3, 7, band.band_width(5)), jnp.float32), jnp.zeros((0, 7), jnp.int32), 5)
    assert rowless.dense(16).shape == (0, 3, 7, 16)


def test_a_layer_scored_at_its_indices_biases_through_a_band_as_it_does_written_out():
    """Template route streams `relative_band` without `[B, H, Q, K]`, a whole call's or a cached one's, whose
    pieces are padded and holed; forced reference stages dense. Its bank 4 by 64: the shared 3 by 5 bank's 15
    gradients sit at float32's last rounding in both arms, whose ratio took 256 seeds to resolve (`seeds_for`;
    row 16856: Inconclusive at 40), this one's 8."""
    from dew.layout import coordinates

    spec = dataclasses.replace(TERMS["relative_bias"], rank=4, extent=64)
    layer = _layer(max_seq_len=BANDED).clone(relative_bias=spec)
    coords = coordinates((1, BANDED), positions=jnp.arange(BANDED)[None])
    stated = MixerCall(AttentionMetadata(coordinates=coords))
    x_shape = jax.ShapeDtypeStruct((1, BANDED, FEATURES), jnp.float32)
    param_shapes = jax.eval_shape(lambda key, x: nn.unbox(layer.init(key, x)), jax.random.key(0), x_shape)

    def draw(seed):
        rng = np.random.default_rng([0xBA4D, seed])
        x = rng.normal(size=(1, BANDED, FEATURES)).astype(np.float32)
        params = jax.tree.map(lambda leaf: jnp.asarray(rng.normal(scale=0.5, size=leaf.shape), leaf.dtype),
                              param_shapes)
        return params, x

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
    banded = (1, HEADS, BANDED, band.band_width(spec.extent))
    with _tracing_on_rime():
        assert quadratic not in staged(MixerCall()) and quadratic in staged(stated)
        assert not staged(None) & {(1, HEADS, queries, BANDED) for queries in (cut, BANDED - cut)}
    with generation.chosen(attention="reference"):
        assert banded not in staged(MixerCall()) and quadratic in staged(MixerCall())

    wide = stepped(layer.clone(ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64)), stated)
    assert_as_exact(_on_rime(stepped(layer, MixerCall())),
                    _on_rime(stepped(layer, stated)), draw, "a relative bias as a band",
                    seeds=SEEDS, truth_fn=attending("reference")(wide))
    wide = layer.clone(ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    assert_as_exact(attending("template")(jax.jit(cached(layer))),
                    attending("reference")(jax.jit(cached(layer))), draw, "a cached relative bias as a band",
                    seeds=SEEDS, truth_fn=attending("reference")(jax.jit(cached(wide))))


def test_a_relative_bias_layer_decodes_each_step_through_its_band_on_rime():
    """A relative bias layer decoded through its cache (`decode_through`: a prefill, then one token a step),
    the cache wider than its band: each step reads as a cached block does
    (`CausalSelfAttention._cursor_step`), its bias the band about its slot (`RelativeTerms.band`) Rime's
    attention takes, never a bias or a mask over the cache's every slot; on par with its whole calls over each
    prefix on the reference path (`as_stepped`, check 1)."""
    spec = dataclasses.replace(TERMS["relative_bias"], rank=4, extent=24)
    capacity, prefill, length = 2048, 37, 42  # A cache wider than the band (`band.band_width`).
    layer = CausalSelfAttention(MixerContext(
        emb_features=FEATURES, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=WIDTH, max_seq_len=capacity,
        qk_norm=False, dtype=jnp.float32), nope=True, relative_bias=spec)
    params = nn.unbox(layer.init(jax.random.key(0), jnp.zeros((ROWS, prefill, FEATURES)), MixerCall()))

    def draw(seed):
        rng = np.random.default_rng([0x19820, seed])
        drawn = jax.tree.map(lambda leaf: jnp.asarray(rng.normal(scale=0.5, size=leaf.shape), leaf.dtype),
                             params)
        return drawn, jnp.asarray(rng.normal(size=(ROWS, length, FEATURES)), jnp.float32)

    def decoded(variables, x):
        return decode_through(layer, variables, x, prefill)[0]

    whole, wide = jax.jit(layer.apply), jax.jit(layer.clone(ctx=dataclasses.replace(
        layer.ctx, dtype=jnp.float64)).apply)
    step = MixerCall(decode=True)
    with _tracing_on_rime():
        _, opened = layer.apply(params, jnp.zeros((ROWS, 1, FEATURES)), step, mutable=["cache"])
        _, wrote = layer.apply({**params, **opened}, jnp.zeros((ROWS, prefill, FEATURES)), step,
                               mutable=["cache"])
        program = jax.make_jaxpr(lambda x: layer.apply({**params, **wrote}, x, step, mutable=["cache"]))(
            jnp.zeros((ROWS, 1, FEATURES)))
    staged = {var.aval.shape for eqn in equations(program.jaxpr) for var in eqn.outvars
              if isinstance(var.aval, ShapedArray)}
    assert (ROWS, HEADS, 1, band.band_width(spec.extent)) in staged
    assert not {(ROWS, HEADS, 1, capacity), (ROWS, 1, 1, capacity)} & staged, staged
    assert_as_exact(_on_rime(jax.jit(decoded)),
                    attending("reference")(lambda v, x: as_stepped(lambda held: whole(v, held), x, prefill)),
                    draw, "a relative bias decoded through its band", seeds=SEEDS,
                    truth_fn=attending("reference")(
                        lambda v, x: as_stepped(lambda held: wide(v, held), x, prefill)))


_BAND_CASES = {
    "sliding": {"causal": True, "window": 300, "extent": 300},
    "full": {"causal": False, "extent": 300},
    "rows-apart": {"causal": True, "extent": 1024, "offset": (0, 2048), "shared": True},
}


@pytest.mark.parametrize("case", sorted(_BAND_CASES))
def test_a_band_bias_on_rime_is_on_par_with_its_dense_bias_on_the_reference_path(case):
    """Native `Kind.BAND` bias holds Check 1 across two `BAND_GROUP`s (sliding, full, wide shared offsets)."""
    queries, heads, kv_heads, width_d = 1024, 4, 2, 32
    opts = _BAND_CASES[case]
    extent, causal, window = opts["extent"], opts["causal"], opts.get("window")
    bwidth = band.band_width(extent)
    first = jnp.broadcast_to(jnp.asarray(opts.get("offset", 0), jnp.int32), (2,))
    rows = 1 if opts.get("shared") else 2
    origins = band.band_origins(first[:, None] + jnp.arange(queries, dtype=jnp.int32), extent)
    at = origins[:, None, :, None] + jnp.arange(bwidth, dtype=jnp.int32)
    inside, clipped_at = (at >= 0) & (at < queries), jnp.clip(at, 0, queries - 1)
    keep = kept(queries, queries, causal=causal, sliding_window=window)

    @jax.jit
    def terms(q, k, v, vals, dout):
        dense = BandBias(vals, origins, extent).dense(queries)
        out, dq, dk, dv, b_grad = traced_attention_terms(q, k, v, dout, keep, bias=dense)
        read = jnp.where(inside, jnp.take_along_axis(
            b_grad, jnp.broadcast_to(clipped_at, (*b_grad.shape[:-1], bwidth)), axis=-1), 0.0)
        return out, dq, dk, dv, read.sum(axis=0, keepdims=True) if rows == 1 else read

    def drawn(seed):
        rng = np.random.default_rng([0x13138, seed])
        q, k, v, cot = (jnp.asarray(rng.standard_normal(s, dtype=np.float32), jnp.bfloat16) for s in (
            (2, queries, heads, width_d), (2, queries, kv_heads, width_d),
            (2, queries, kv_heads, width_d), (2, queries, heads, width_d)))
        vals = jnp.asarray(np.float32(0.5) * rng.standard_normal((rows, heads, queries, bwidth),
                                                                 dtype=np.float32), jnp.float32)
        return q, k, v, vals, cot

    def attended(implementation):
        def call(q, k, v, vals):
            bias = BandBias(vals, origins, extent)
            return scaled_dot_product_attention(
                q, k, v, bias=bias.dense(queries) if implementation == "reference" else bias,
                causal=causal, sliding_window=window, implementation=implementation)

        return with_gradients(call)

    assert_as_exact(jax.jit(attended("rime")), jax.jit(attended("reference")), drawn,
                    f"a {case} band of extent {extent} on Rime's attention", seeds=SEEDS, terms=terms)


def test_a_cached_blocks_band_on_rime_is_on_par_with_its_dense_bias_on_the_reference_path():
    """A cached block's few queries over a cache wider than their band, each row's band from its own first
    slot (`band.band_origins` of its queries' slots, a decode or verify step's relative bias,
    `RelativeTerms.band`): on Rime's attention, each row's band origins its own (`composites.Bias`' band), on
    par with its dense bias on the reference path (check 1)."""
    queries, keys, heads, kv_heads, width_d, extent = 6, 2048, 4, 2, 32, 300
    slots = jnp.asarray([1000, 1700], jnp.int32)[:, None] + jnp.arange(queries, dtype=jnp.int32)[None, :]
    origins = band.band_origins(slots, extent)
    bwidth = band.band_width(extent)

    def drawn(seed):
        rng = np.random.default_rng([0x19820, seed])
        q, k, v = (jnp.asarray(rng.standard_normal(s, dtype=np.float32), jnp.bfloat16) for s in (
            (2, queries, heads, width_d), (2, keys, kv_heads, width_d), (2, keys, kv_heads, width_d)))
        vals = jnp.asarray(np.float32(0.5) * rng.standard_normal((2, heads, queries, bwidth),
                                                                 dtype=np.float32), jnp.float32)
        cot = jnp.asarray(rng.standard_normal((2, queries, heads, width_d), dtype=np.float32), jnp.bfloat16)
        return q, k, v, vals, cot

    def attended(implementation):
        def call(q, k, v, vals):
            bias = BandBias(vals, origins, extent)
            return scaled_dot_product_attention(
                q, k, v, bias=bias.dense(keys) if implementation == "reference" else bias,
                implementation=implementation)

        return with_gradients(call)

    assert_as_exact(jax.jit(attended("rime")), jax.jit(attended("reference")), drawn,
                    "a cached block's band on Rime's attention", seeds=SEEDS)


