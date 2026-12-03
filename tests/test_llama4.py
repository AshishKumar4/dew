"""Llama 4's attention rules and expert weighting against transformers 5.16.1.

The block fixtures come from tools/hf_reference_b.py: one
`Llama4TextAttention` run as a local layer (interleaved rope, L2 q/k norm,
chunk 4) and as a global layer (no rope, temperature tuning at floor_scale
4), and one `Llama4TextMoe`. Everything runs at fp32 on CPU, and each
parity test states its tolerance and the largest difference observed.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from interop_support import fixture_arrays
from model_support import as_stepped
from reference_error import assert_as_exact

from dew.nn.inputs import MixerCall
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import AttentionMixer

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "llama4"
HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 32, 4, 2, 8


def fixture(name: str) -> dict:
    return fixture_arrays(FIXTURES / f"{name}.npz")


def attention(*, use_rope: bool, attention_chunk_size: int | None = None, dtype=None):
    """A layer of the kinds Llama 4's translator emits, with the fixture's geometry: a rotated one
    turning adjacent pairs under the weightless L2 norm, or one without positions scaling its queries
    by their place at floor_scale 4; computing in `dtype`, its context's."""
    context = MixerContext(emb_features=HIDDEN, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                           max_seq_len=32, rope_theta=500000.0, attention_chunk=attention_chunk_size,
                           qk_norm=use_rope, dtype=dtype)
    mixer = (AttentionMixer(rotary_pairs="adjacent", qk_norm_weight=False) if use_rope
             else AttentionMixer(nope=True, temperature_tuning=(4.0, 0.1)))
    return mixer.build(context)()


TUNED_SEEDS = 8
"""The declared seeds for check 1 of the tuned windowed and nGPT layers (`assert_as_exact`), sized on armada
by `seeds_for` (8 each)."""
TUNED_WINDOW, TUNED_FLOOR, TUNED_SCALE, TUNED_THETA = 4, 3.0, 0.5, 10000.0


TUNED_LENGTH = 12
"""The tokens a row of the temperature checks draws."""


def drawn_layer(module, stream: int):
    """A draw for a layer's check: `seed`'s two rows of `TUNED_LENGTH` hidden states from stream
    `stream`, and the layer's own weights initialized at `seed`."""
    def draw(seed):
        rows = np.random.default_rng([stream, seed]).standard_normal((2, TUNED_LENGTH, HIDDEN))
        params = nn.unbox(module.init(jax.random.key(seed), jnp.zeros((1, TUNED_LENGTH, HIDDEN))))
        return rows.astype(np.float32), jax.tree.map(np.asarray, params)
    return draw


def tuned_layer(dtype=jnp.float32):
    """A windowed kind's attention rotating halves and tuning its temperature, which no Llama 4 layer
    combines: the options compose as any attention's."""
    context = MixerContext(emb_features=HIDDEN, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                           max_seq_len=32, rope_theta=TUNED_THETA, sliding_window=TUNED_WINDOW, qk_norm=False,
                           dtype=dtype)
    return AttentionMixer(temperature_tuning=(TUNED_FLOOR, TUNED_SCALE)).build(context)()


def tuned_equation(hidden, params, dtype):
    """The layer written out: the projections, half-pair rotary at theta, each query times
    log1p(floor((p + 1) / floor_scale)) * attn_scale + 1, a causal window of `TUNED_WINDOW` keys
    (its own included), grouped key-value heads, 1/sqrt(d) and the output projection, in `dtype`."""
    p = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype), params["params"])
    x = jnp.asarray(hidden, dtype)
    batch, length, _ = x.shape

    def heads(name, count):
        return (x @ p[name]["kernel"].reshape(HIDDEN, -1)).reshape(batch, length, count, HEAD_DIM)

    q, k, v = heads("q_proj", HEADS), heads("k_proj", KV_HEADS), heads("v_proj", KV_HEADS)
    places = jnp.arange(length, dtype=dtype)
    angles = places[:, None] * TUNED_THETA ** (-jnp.arange(0, HEAD_DIM, 2, dtype=dtype) / HEAD_DIM)
    cos, sin = jnp.cos(angles)[None, :, None], jnp.sin(angles)[None, :, None]

    def rotated(t):
        first, second = t[..., :HEAD_DIM // 2], t[..., HEAD_DIM // 2:]
        return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)

    temperature = jnp.log1p(jnp.floor((places + 1) / TUNED_FLOOR)) * TUNED_SCALE + 1
    q = rotated(q) * temperature[None, :, None, None]
    k = jnp.repeat(rotated(k), HEADS // KV_HEADS, axis=2)
    v = jnp.repeat(v, HEADS // KV_HEADS, axis=2)
    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) / jnp.sqrt(jnp.asarray(HEAD_DIM, dtype))
    query, key = jnp.arange(length)[:, None], jnp.arange(length)[None, :]
    seen = (key <= query) & (key > query - TUNED_WINDOW)
    weights = jax.nn.softmax(jnp.where(seen, logits, -jnp.inf), axis=-1)
    attended = jnp.einsum("bhqk,bkhd->bqhd", weights, v).reshape(batch, length, -1)
    return attended @ p["o_proj"]["kernel"].reshape(-1, HIDDEN)


def test_a_windowed_kind_tunes_its_temperature_as_written():
    """A windowed attention kind rotating halves and tuning its query temperature computes its written
    equation (`tuned_equation`), full and through a cache (a prefill, then a token a call), on par
    with the equation in float32, the cached steps' each at the width it reads (`as_stepped`), against
    float64 (check 1)."""
    module = tuned_layer()
    length = TUNED_LENGTH
    draw = drawn_layer(module, 1614)

    @jax.jit
    def full(hidden, params):
        return module.apply(params, hidden)

    @jax.jit
    def cached(hidden, params):
        state = {**nn.unbox(module.init(jax.random.key(0), hidden[:, :1], MixerCall(decode=True))), **params}
        steps = []
        for start, stop in [(0, 7)] + [(position, position + 1) for position in range(7, length)]:
            step, mutated = module.apply(state, hidden[:, start:stop], MixerCall(decode=True),
                                         mutable=["cache"])
            state = {**state, "cache": mutated["cache"]}
            steps.append(step)
        return jnp.concatenate(steps, axis=1)

    def written(hidden, params):
        return tuned_equation(hidden, params, jnp.float32)

    def truth(hidden, params):
        return tuned_equation(hidden, params, jnp.float64)

    def stepped(hidden, params):
        return as_stepped(lambda held: written(held, params), hidden, 7)

    for ours, reference, label in ((full, written, "tuned windowed layer"),
                                   (cached, stepped, "tuned windowed layer, cached")):
        assert_as_exact(ours, jax.jit(reference), draw, label, seeds=TUNED_SEEDS, truth_fn=truth)


def ngpt_layers(dtype=jnp.float32):
    """An nGPT attention with the temperature tuned, and the same attention untuned, at `dtype`."""
    from dew.nn.ngpt import NGPT

    context = MixerContext(emb_features=HIDDEN, num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM,
                           max_seq_len=32, rope_theta=TUNED_THETA, qk_norm=False,
                           ngpt=NGPT(std=0.02, alpha=1.0), dtype=dtype)
    return (AttentionMixer(temperature_tuning=(TUNED_FLOOR, TUNED_SCALE)).build(context)(),
            AttentionMixer().build(context)())


def test_a_tuned_temperature_holds_through_an_ngpt_query():
    """nGPT puts a rotated query on the unit sphere times its gain squared, so the temperature scales
    it after that: a tuned nGPT layer's row at place p is the untuned layer's row p with its query gain
    raised by the square root of p's temperature (each row reads its own query alone), on par against
    float64 (check 1)."""
    from dew.nn.mixers.attention import temperature_scale

    tuned, _ = ngpt_layers()
    length = TUNED_LENGTH
    draw = drawn_layer(tuned, 1615)

    def regained(dtype):
        _, untuned = ngpt_layers(dtype)

        def rows(hidden, params):
            wide = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype), params)
            temperature = temperature_scale(jnp.arange(length), TUNED_FLOOR, TUNED_SCALE, dtype=dtype)
            picked = []
            for place in range(length):
                gained = {**wide, "params": {**wide["params"],
                                             "sqk": wide["params"]["sqk"] * jnp.sqrt(temperature[place])}}
                picked.append(untuned.apply(gained, jnp.asarray(hidden, dtype))[:, place])
            return jnp.stack(picked, axis=1)
        return rows

    ours = jax.jit(lambda hidden, params: tuned.apply(params, hidden))
    assert_as_exact(ours, jax.jit(regained(jnp.float32)), draw, "tuned nGPT layer", seeds=TUNED_SEEDS,
                    truth_fn=regained(jnp.float64))
