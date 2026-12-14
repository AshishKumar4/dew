"""Composed attention variants (`forgetting_attention`, `differential_attention`, parallax's tiled walk) and
template metamorphic properties (causal prefix equivalence and decode split-count invariance)."""

import functools

import hypothesis
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import qkv
from generation_support import INTERPRETS
from hypothesis import strategies as st
from reference_error import assert_as_exact, with_gradients

from dew.nn import decode_geometry
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.differential_attention import differential_attention
from dew.nn.forgetting_attention import forgetting_attention
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
    attention_decode,
    attention_mosaic,
    attention_parallax,
    attention_portable,
    attention_triton,
    merged,
)
from dew.nn.kernels.templates.attention import Kept

SEEDS = 8
DIFFERENTIAL_SEEDS = 128
ROWS, LENGTH, HEADS, KV_HEADS, WIDTH = 2, 96, 4, 2, 32


def _cotangent(seed: int, shape: tuple) -> jax.Array:
    return jax.random.normal(jax.random.PRNGKey(seed + 1000), shape, jnp.bfloat16)


def _forgetting(segment_ids=None, implementation="template"):
    def ours(query, key, value, gates):
        return forgetting_attention(query, key, value, gates, segment_ids=segment_ids,
                                    implementation=implementation)

    def reference(query, key, value, gates):
        prefix = jnp.cumsum(jax.nn.log_sigmoid(gates), axis=1).transpose(0, 2, 1)
        bias = prefix[:, :, :, None] - prefix[:, :, None, :]
        return scaled_dot_product_attention(query, key, value, causal=True, bias=bias,
                                            segment_ids=segment_ids, implementation="reference")

    return ours, reference


def test_forgetting_attention_holds_check_1_against_its_logits_written_out():
    """FoX causal forgetting attention holds Check 1 (unpacked and packed) on both `template` and `auto`."""
    def draw(seed):
        query, key, value = qkv((ROWS, LENGTH, HEADS, WIDTH), jnp.bfloat16, seed=seed,
                                kv_shape=(ROWS, LENGTH, KV_HEADS, WIDTH))
        gates = jax.random.normal(jax.random.PRNGKey(seed + 500), (ROWS, LENGTH, HEADS), jnp.float32) + 2.0
        return query, key, value, gates, _cotangent(seed, (ROWS, LENGTH, HEADS, WIDTH))

    routes = ("template", "auto")
    for packed in (False, True):
        segment_ids = jnp.repeat(jnp.asarray([[1] * 40 + [2] * 56]), ROWS, axis=0) if packed else None
        arms = {route: with_gradients(_forgetting(segment_ids, route)[0]) for route in routes}
        ref = with_gradients(_forgetting(segment_ids, "template")[1])
        assert_as_exact(jax.jit(lambda *xs, arms=arms: {r: fn(*xs) for r, fn in arms.items()}),
                        jax.jit(lambda *xs, ref=ref: dict.fromkeys(routes, ref(*xs))), draw,
                        f"forgetting attention {'packed' if packed else 'one document'}", seeds=SEEDS)


def test_a_forget_prefix_sums_as_foxs_reference_and_compensates_where_accurate():
    """`forget_prefix` sums a document's log gates as FoX's reference does, a plain fp32 `cumsum`, bit for
    bit; a packed document's prefix is its own, whatever an earlier document's gates (-2^30 among them, row
    7609); and under a run's accurate forms (`generation.run_precision`) its prefix is compensated, the
    float64 sum rounded once, and the one `forgetting_attention` adds to its logits there (row 16689)."""
    from dew.nn.attention import SeparableBias
    from dew.nn.forgetting_attention import forget_prefix
    from dew.nn.numerics import ACCURATE
    from dew.nn.precision import softplus

    gates = jax.random.normal(jax.random.PRNGKey(7), (ROWS, LENGTH, HEADS), jnp.float32) * 4 + 2
    terms = -softplus(-gates)
    plain = forget_prefix(gates)
    np.testing.assert_array_equal(plain, jnp.cumsum(terms, axis=1).transpose(0, 2, 1))
    segment_ids = jnp.repeat(jnp.asarray([[1] * 40 + [2] * 56]), ROWS, axis=0)
    drowned = forget_prefix(gates.at[:, :40].set(-2.0 ** 30), segment_ids)
    np.testing.assert_array_equal(forget_prefix(gates, segment_ids)[..., 40:], drowned[..., 40:])
    rounded = np.cumsum(np.asarray(terms, np.float64), axis=1).transpose(0, 2, 1).astype(np.float32)
    # The gates tell the two sums apart, so the run's forms decide which one a call takes.
    assert not np.array_equal(plain, rounded)
    query, key, value = qkv((ROWS, LENGTH, HEADS, WIDTH), jnp.float32, seed=7,
                            kv_shape=(ROWS, LENGTH, KV_HEADS, WIDTH))
    with generation.run_precision(ACCURATE):
        np.testing.assert_array_equal(forget_prefix(gates), rounded)
        prefix = jnp.asarray(rounded)
        np.testing.assert_array_equal(
            forgetting_attention(query, key, value, gates),
            scaled_dot_product_attention(query, key, value, causal=True, bias=SeparableBias(prefix, -prefix)))


@pytest.mark.mesh(devices=2)
def test_a_forget_prefix_over_rows_an_explicit_axis_splits_is_split_as_they_are():
    """`forget_prefix` over gates whose rows an Explicit axis splits, their document ids held whole: each
    document's starts are placed as the gates' tokens are, so its prefix, plain or compensated (a run's
    accurate forms), traces and is split as its gates."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.nn.forgetting_attention import forget_prefix
    from dew.nn.numerics import ACCURATE

    mesh = jax.make_mesh((2,), ("fsdp",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    gates = jax.ShapeDtypeStruct((2, LENGTH, 1), jnp.float32, sharding=NamedSharding(mesh, P("fsdp")))
    ids = jax.ShapeDtypeStruct((2, LENGTH), jnp.int32, sharding=NamedSharding(mesh, P()))
    with jax.set_mesh(mesh):
        prefixes = [jax.eval_shape(forget_prefix, gates, ids)]
        with generation.run_precision(ACCURATE):
            prefixes.append(jax.eval_shape(forget_prefix, gates, ids))
    placed = [(prefix.shape, prefix.sharding.spec[0], any(prefix.sharding.spec[1:])) for prefix in prefixes]
    assert placed == [((2, 1, LENGTH), "fsdp", False)] * 2, prefixes


def test_differential_attention_holds_check_1_against_its_two_softmaxes_written_out():
    """Differential attention holds Check 1 for output and all gradients including `lambdas`."""
    def draw(seed):
        first = qkv((ROWS, LENGTH, HEADS, WIDTH), jnp.bfloat16, seed=seed,
                    kv_shape=(ROWS, LENGTH, KV_HEADS, WIDTH))
        second = qkv((ROWS, LENGTH, HEADS, WIDTH), jnp.bfloat16, seed=seed + 100,
                     kv_shape=(ROWS, LENGTH, KV_HEADS, WIDTH))
        lambdas = jax.random.uniform(jax.random.PRNGKey(seed + 700), (HEADS,), jnp.float32, 0.1, 0.9)
        return (first[0], first[1], second[0], second[1], first[2], lambdas,
                _cotangent(seed, (ROWS, LENGTH, HEADS, WIDTH)))

    def ours(q1, k1, q2, k2, value, lambdas):
        return differential_attention((q1, q2), (k1, k2), value, lambdas)

    def reference(q1, k1, q2, k2, value, lambdas):
        first, second = (scaled_dot_product_attention(q, k, value, causal=True, implementation="reference")
                         for q, k in ((q1, k1), (q2, k2)))
        return first - lambdas[None, None, :, None].astype(second.dtype) * second

    assert_as_exact(jax.jit(with_gradients(ours)), jax.jit(with_gradients(reference)), draw,
                    "differential attention", seeds=DIFFERENTIAL_SEEDS)


def test_parallax_walked_over_two_key_tiles_holds_check_1_against_its_softmax_written_out():
    """Causal parallax attention walked a key tile at a time (`attention_parallax.KEY_TILE`), over two tiles
    the second partial, holds Check 1 for its output and every gradient against its dense formula: each
    tile's change of maximum rescales what the earlier tiles summed, no derivative passes through that
    rescaling, and the first query, seeing one key alone, takes no softmax gradient."""
    length = attention_parallax.KEY_TILE + 32
    spans = template.spans(length, length, ROWS, causal=True)

    def draw(seed):
        shape, kv_shape = (ROWS, length, HEADS, WIDTH), (ROWS, length, KV_HEADS, WIDTH)
        query, key, value = qkv(shape, jnp.float32, seed=seed, kv_shape=kv_shape)
        second, second_key, _ = qkv(shape, jnp.float32, seed=seed + 100, kv_shape=kv_shape)
        return query, second, key, second_key, value, _cotangent(seed, shape).astype(jnp.float32)

    def ours(query, second, key, second_key, value):
        return attention_parallax.attend(query, second, key, second_key, value, spans)

    def written_out(query, second, key, second_key, value):
        group = query.shape[2] // key.shape[2]
        key, second_key, value = (jnp.repeat(x, group, axis=2) for x in (key, second_key, value))
        logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
        weights = jax.nn.softmax(jnp.where(jnp.tri(length, dtype=bool), logits, -jnp.inf), axis=-1)
        seconds = jnp.einsum("bqhd,bkhd->bhqk", second, second_key)
        mean = jnp.sum(weights * seconds, axis=-1, keepdims=True)
        return jnp.einsum("bhqk,bkhd->bqhd", weights * (1 + mean - seconds), value)

    assert_as_exact(jax.jit(with_gradients(ours)), jax.jit(with_gradients(written_out)), draw,
                    "causal parallax over two key tiles", seeds=SEEDS)


def test_parallaxs_reverse_holds_one_key_tile_at_a_time():
    """Parallax's first-order reverse holds a key tile's weights at a time, never every tile's: doubling its
    keys from 16 tiles to 32 grows its compiled temporaries by less than an eighth of the added keys' weights
    (`[B, H, Q, K]` in fp32), all of which a reverse keeping each tile's would hold."""
    queries, tile = 4096, attention_parallax.KEY_TILE

    def temporaries(tiles: int) -> int:
        keys = tiles * tile
        spans = template.spans(queries, keys, 1)
        shape, kv_shape = (1, queries, HEADS, WIDTH), (1, keys, KV_HEADS, WIDTH)

        def loss(*operands):
            return jnp.sum(attention_parallax.attend(*operands, spans))

        operands = [jax.ShapeDtypeStruct(s, jnp.float32)
                    for s in (shape, shape, kv_shape, kv_shape, kv_shape)]
        compiled = jax.jit(jax.grad(loss, argnums=tuple(range(5)))).lower(*operands).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    added = 16 * tile * queries * HEADS * 4
    grown = temporaries(32) - temporaries(16)
    assert grown < added / 8, (grown, added)


_META_Q = 48
_CAUSAL_SPANS = template.spans(_META_Q, _META_Q, ROWS, causal=True)


@jax.jit
def _causal_whole_masked(query, key, value, prefix):
    mask = (jnp.arange(_META_Q) < prefix)[None, :, None, None]
    out = attention_portable.xla_mainloop(attention_portable.Tiles(32, 32, attention_triton.BLOCK),
                                          query, key, value, _CAUSAL_SPANS)
    return jnp.where(mask, out, 0)


@jax.jit
def _causal_cut_masked(query, key, value, prefix):
    mask = (jnp.arange(_META_Q) < prefix)[None, :, None, None]
    cut = template.spans(_META_Q, _META_Q, ROWS, causal=True, lengths=jnp.full((ROWS,), prefix, jnp.int32))
    return jnp.where(mask, template.reference(query, key, value, cut), 0)


@hypothesis.settings(max_examples=10, deadline=None)
@hypothesis.given(prefix=st.integers(1, _META_Q - 1))
def test_a_causal_calls_first_queries_are_the_call_cut_to_them(prefix):
    """Causal prefix invariance: first `prefix` queries of a whole causal call match the cut call."""
    limit = jnp.asarray(prefix, jnp.int32)
    q_shape, kv_shape = (ROWS, _META_Q, HEADS, WIDTH), (ROWS, _META_Q, KV_HEADS, WIDTH)
    assert_as_exact(_causal_whole_masked, _causal_cut_masked,
                    lambda seed: (*qkv(q_shape, jnp.bfloat16, seed=seed, kv_shape=kv_shape), limit),
                    "causal call's first queries", seeds=SEEDS)


_DEC_ROWS, _DEC_KEYS, _DEC_HEADS, _DEC_KV = 2, 512, 8, 2


def _decode_spans(lengths):
    return template.spans(1, _DEC_KEYS, _DEC_ROWS, lengths=jnp.asarray(lengths, jnp.int32))


@functools.partial(jax.jit, static_argnames="slices")
def _sliced_step(query, key, value, lengths, *, slices: int):
    spans = _decode_spans(lengths)
    with generation.assumed("sm90"):
        rows, row_spans, _ = attention_decode.packed(query, spans, _DEC_KV)
        config = attention_decode.plan(rows, key, value, row_spans, None, scale=None,
                                       target=generation.gpu_target()).config
        with tuning.pinned({attention_mosaic.MosaicForward: config}):
            walked = attention_mosaic.forward(
                rows, key, value, row_spans, template.Hooks(), scale=None, natural=False,
                residuals=Kept.OUTPUT, interpret=True, out_dtype=jnp.float32, masked=True, splits=slices,
                subtracted=True)
            spec = attention_decode.merge_spec(rows, row_spans, None, scale=None)
            if slices == 1:
                merged_rows = walked[0]
            else:
                assert isinstance(walked, attention_mosaic.SplitOutput)
                state = merged.merged_padded(spec, walked.padded, walked.stacked,
                                             queries=rows.shape[1], width=value.shape[-1])
                merged_rows = algebra.finish(spec, state, initial=True, normalized=True)[0]
        return decode_geometry.ungrouped_rows(merged_rows, _DEC_HEADS).astype(query.dtype)


@jax.jit
def _whole_step(query, key, value, lengths):
    return template.reference(query, key, value, _decode_spans(lengths))


@INTERPRETS
def test_a_decode_steps_keys_cut_into_any_slice_count_merge_to_its_attention_interpreted():
    """Decode split-count invariance (1, 2, 8 slices, including length-1/full extremes) holds Check 1."""
    def lengths_draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        q = jax.random.normal(streams[0], (_DEC_ROWS, 1, _DEC_HEADS, 64), jnp.bfloat16)
        k, v = (jax.random.normal(s, (_DEC_ROWS, _DEC_KEYS, _DEC_KV, 64), jnp.bfloat16) for s in streams[1:])
        lengths = (jnp.asarray((1, _DEC_KEYS) if seed == 0 else (_DEC_KEYS, 1), jnp.int32) if seed < 2
                   else jax.random.randint(jax.random.key(seed + 1000), (_DEC_ROWS,), 1, _DEC_KEYS + 1))
        return q, k, v, lengths

    counts = (1, 2, 8)
    keys = tuple(f"slices-{count}" for count in counts)
    assert_as_exact(
        lambda q, k, v, lens: {f"slices-{c}": _sliced_step(q, k, v, lens, slices=c) for c in counts},
        lambda q, k, v, lens: dict.fromkeys(keys, _whole_step(q, k, v, lens)),
        lengths_draw, "decode step cut into 1, 2, and 8 slices", seeds=SEEDS)
