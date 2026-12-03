"""GPT OSS eager-attention parity from tools/gpt_oss_reference.py."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_computes_the_oracle, chain_roundings

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels.templates.attention import dropout_keep, dropout_seed


@pytest.mark.parametrize("dropout_rate", [0.0, 0.25])
def test_sinks_a_softcap_and_dropout_compose_on_one_reference_path(dropout_rate):
    """Sinks, Gemma 2's softcap and probability dropout ride one score
    pipeline (`reference_attention`): run in float64, a grouped causal call
    with all three, training or not, computes the float64 oracle (the scaled
    logits capped, the causal mask, a softmax a sink joins, the weights the
    draw keeps over the keep rate, the value product) within float64
    rounding."""
    with jax.enable_x64(new_val=True):
        keys = jax.random.split(jax.random.key(0), 4)
        query = jax.random.normal(keys[0], (2, 6, 4, 8), jnp.float64)
        key, value = (jax.random.normal(drawn, (2, 6, 2, 8), jnp.float64) for drawn in keys[1:3])
        sinks = jax.random.normal(keys[3], (4,), jnp.float64)
        rng = jax.random.key(1)

        def attend(query, key, value, sinks):
            return scaled_dot_product_attention(
                query, key, value, sinks=sinks, softcap=2.0, causal=True, implementation="xla",
                dropout_rate=dropout_rate, dropout_rng=rng, deterministic=False)

        group = jnp.arange(4) // 2
        raw = jnp.einsum("bqhd,bkhd->bhqk", query, key[:, :, group]) / np.sqrt(8)
        logits = jnp.where(jnp.tril(jnp.ones((6, 6), bool)), 2.0 * jnp.tanh(raw / 2.0), -jnp.inf)
        sink = jnp.broadcast_to(sinks[None, :, None, None], (2, 4, 6, 1))
        weights = jax.nn.softmax(jnp.concatenate([logits, sink], -1), axis=-1)[..., :-1]
        if dropout_rate:
            keep = dropout_keep(dropout_seed(rng), dropout_rate, weights.shape)
            scale = jnp.asarray(1.0 / (1.0 - dropout_rate), weights.dtype)
            weights = weights * jnp.where(keep, scale, 0)
        truth = jnp.einsum("bhqk,bkhd->bqhd", weights, value[:, :, group])
        assert_computes_the_oracle(
            np.asarray(attend(query, key, value, sinks)), np.asarray(truth), "sinks, softcap and dropout",
            roundings=chain_roundings(jax.make_jaxpr(attend)(query, key, value, sinks)))


def _scores_whole(attend, *operands) -> bool:
    """Whether `attend`'s program forms a whole score array of its operands' every row, head, query and key
    (`[..., Q, K]` of `B H Q K` entries) in the memory its kernels' launches read and write, at any depth
    but a kernel's own, its launch's outputs among them (`reference_error.equations` pruning
    `programs.opaque`): the reference path's, which a streamed kernel never holds; a key mask, `[B, 1, Q,
    K]`, holds no head's."""
    from reference_error import equations

    from dew.nn import programs

    rows, queries, heads, _ = operands[0].shape
    keys = operands[1].shape[1]

    def whole(shape) -> bool:
        return tuple(shape[-2:]) == (queries, keys) and np.prod(shape) >= rows * heads * queries * keys

    return any(whole(getattr(var.aval, "shape", ())) for equation in equations(
        jax.make_jaxpr(attend)(*operands).jaxpr, prune=programs.opaque) for var in equation.outvars)


def test_a_querys_own_sinks_stream_where_the_kernels_taking_a_heads_alone_refuse_them():
    """Each query's own sinks (`[B, S, H]`, projected) on a TPU's causal bf16 call and an H100's decode step:
    splash, which takes a head's (`[H]`), refuses them by name, its refusals naming the requirement, and the
    call left to its selectors streams them, forming no whole `[B, H, Q, K]` score array as the reference
    path does. The
    route was overridden after selection, so a published route named splash while the template ran, and
    then left to the reference path's whole scores (row 13108)."""
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.kernels import generation
    from dew.nn.kernels.selection import KernelRefused

    def attend(sinks, **options):
        return lambda q, k, v: scaled_dot_product_attention(q, k, v, sinks=sinks, **options)

    # A call long enough to take its kernels' tiles, short enough to trace in seconds: at 2048 queries the
    # TPU template's trace took 87 s and the decode step's over 4096 keys 33 s, past the file's group target
    # (row 14006).
    query = jnp.zeros((1, 256, 4, 128), jnp.bfloat16)
    sinks = jnp.zeros((1, 256, 4), jnp.float32)
    with generation.assumed("v5e"):
        with pytest.raises(KernelRefused) as refused:
            attend(sinks, causal=True, implementation="tpu")(query, query, query)
        assert "query_sinks" in {refusal.code for refusal in refused.value.refusals}
        assert not _scores_whole(attend(sinks, causal=True), query, query, query)
        assert _scores_whole(attend(sinks, causal=True, implementation="reference"), query, query, query)
    step, cache = jnp.zeros((2, 1, 4, 128), jnp.bfloat16), jnp.zeros((2, 512, 4, 128), jnp.bfloat16)
    lengths, own = jnp.asarray([400, 300], jnp.int32), jnp.zeros((2, 1, 4), jnp.float32)
    with generation.assumed("sm90"):
        assert not _scores_whole(attend(own, key_value_seq_lengths=lengths), step, cache, cache)
        assert _scores_whole(attend(own, key_value_seq_lengths=lengths, implementation="reference"),
                             step, cache, cache)
