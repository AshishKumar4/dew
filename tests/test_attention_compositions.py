"""Composed attention variants (`forgetting_attention`, `differential_attention`) and their forget prefix's
sums, each held to its logits written out (check 1)."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import qkv
from reference_error import assert_as_exact, with_gradients

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.differential_attention import differential_attention
from dew.nn.forgetting_attention import forgetting_attention
from dew.nn.kernels import generation

SEEDS = 8
DIFFERENTIAL_SEEDS = 128
ROWS, LENGTH, HEADS, KV_HEADS, WIDTH = 2, 96, 4, 2, 32


def _cotangent(seed: int, shape: tuple) -> jax.Array:
    return jax.random.normal(jax.random.PRNGKey(seed + 1000), shape, jnp.bfloat16)


def _forgetting(segment_ids=None, implementation="rime"):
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
    """FoX causal forgetting attention holds Check 1 (unpacked and packed) on both `rime` and `auto`."""
    def draw(seed):
        query, key, value = qkv((ROWS, LENGTH, HEADS, WIDTH), jnp.bfloat16, seed=seed,
                                kv_shape=(ROWS, LENGTH, KV_HEADS, WIDTH))
        gates = jax.random.normal(jax.random.PRNGKey(seed + 500), (ROWS, LENGTH, HEADS), jnp.float32) + 2.0
        return query, key, value, gates, _cotangent(seed, (ROWS, LENGTH, HEADS, WIDTH))

    routes = ("rime", "auto")
    for packed in (False, True):
        segment_ids = jnp.repeat(jnp.asarray([[1] * 40 + [2] * 56]), ROWS, axis=0) if packed else None
        arms = {route: with_gradients(_forgetting(segment_ids, route)[0]) for route in routes}
        ref = with_gradients(_forgetting(segment_ids, "rime")[1])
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


_DEC_ROWS, _DEC_KEYS, _DEC_HEADS, _DEC_KV = 2, 512, 8, 2


