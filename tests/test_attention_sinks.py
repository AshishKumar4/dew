"""GPT OSS eager-attention parity from tools/gpt_oss_reference.py."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.attention import scaled_dot_product_attention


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
