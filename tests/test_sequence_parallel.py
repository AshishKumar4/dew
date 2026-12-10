"""Sequence-parallel attention and Mamba-2 on the simulated 8-device mesh,
and cuDNN's attention inside both exchanges on two GPUs.

Under a mesh whose sequence axis is above one, the attention seam runs one
of two exchanges. The all-to-all one (Ulysses) trades every shard's rows of
the sequence for a slice of the heads, attends whole sequences, and trades
back. The all-gather one splits the queries over that axis, gathers keys and
values whole once a layer, and reorders a causal call's queries into the
striped layout that gives every shard the same causal work, with the
positions carried into the mask and the output put back in sequence order.
The proof is equality with whole sequences: the same loss, the same
gradients, the same attention output, for both.

Mamba-2 splits its conv and its scan over the same axis: each shard reads
the previous shard's conv tail and starts its scan from the state the
earlier shards leave, and the proof is the same, the layer's output and
gradients and a hybrid model's training step against whole sequences.
"""

import functools

import jax
import jax.numpy as jnp
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, with_gradients

from dew.nn.attention import attention_kernel, scaled_dot_product_attention
from dew.nn.attention_parallel import exchanged_heads_attention, gathered_keys_attention
from dew.nn.kernels.templates import attention as template
from dew.training import MeshSpec

EXCHANGES = {"all_to_all": exchanged_heads_attention, "all_gather": gathered_keys_attention}

VOCAB = 64
SEQ_LEN = 16
BATCH = 8
SPLIT = MeshSpec(fsdp=4, sequence=2)


# --------------------------------------------------------------------------
# The striped order
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# The attention seam
# --------------------------------------------------------------------------


def heads(key, kv_heads):
    q_key, k_key, v_key = jax.random.split(key, 3)
    query = jax.random.normal(q_key, (BATCH, SEQ_LEN, 4, 8), jnp.float32)
    key_ = jax.random.normal(k_key, (BATCH, SEQ_LEN, kv_heads, 8), jnp.float32)
    value = jax.random.normal(v_key, (BATCH, SEQ_LEN, kv_heads, 8), jnp.float32)
    return query, key_, value


def through(exchange, query, key, value, *, implementation="reference", **call):
    """One attention call through the named exchange, over the mesh's
    sequence axis, whichever the per-call choice would have taken; a dropping
    call (`dropout_rate`, `dropout_rng`) draws from its rng's words as
    `scaled_dot_product_attention` does."""
    kernel = functools.partial(attention_kernel, implementation=implementation)
    rng = call.get("dropout_rng")
    return EXCHANGES[exchange](
        kernel, query, key, value, jax.sharding.get_abstract_mesh().shape["sequence"],
        causal=call.get("causal", False), sliding_window=call.get("sliding_window"),
        mask=call.get("mask"), bias=call.get("bias"), sinks=call.get("sinks"),
        key_value_seq_lengths=call.get("key_value_seq_lengths"),
        dropout_rate=call.get("dropout_rate", 0.0),
        dropout_seed=None if rng is None else template.dropout_seed(rng))


# Heads split over tensor then sequence (2x2), and four sequence shards over
# two key heads, which the exchange repeats to four and no further.
def _variables(jaxpr) -> list:
    """Every variable `jaxpr` and the programs it holds define."""
    found = []
    for equation in jaxpr.eqns:
        found.extend(equation.outvars)
        for value in equation.params.values():
            for inner in (value if isinstance(value, (tuple, list)) else (value,)):
                held = getattr(inner, "jaxpr", inner)
                if hasattr(held, "eqns"):
                    found.extend(_variables(held))
    return found


def cudnn_runs_inside_either_exchange(exchange, causal):
    """cuDNN's partitioning rule refuses queries split unlike their keys
    (`_check_qkv_bias_mask_spec` in jax/_src/cudnn/fused_attention_stablehlo.py),
    which is what the gather hands a kernel it leaves to GSPMD: every call
    that took the gather failed to compile on a GPU. Both exchanges run the
    kernel on local arrays: the split call's output and every gradient on par
    with the same cuDNN call on one GPU, from float64 (check 1, the truth the
    reference path's float64 run)."""
    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        query = jax.random.normal(keys[0], (2, 256, 4, 64), jnp.bfloat16)
        key, value = (jax.random.normal(k, (2, 256, 2, 64), jnp.bfloat16) for k in keys[1:3])
        return query, key, value, jax.random.normal(keys[3], query.shape, jnp.bfloat16)

    def whole(implementation):
        return lambda q, k, v: scaled_dot_product_attention(q, k, v, causal=causal,
                                                            implementation=implementation)

    def split(q, k, v):
        return through(exchange, q, k, v, causal=causal, implementation="cudnn")

    traced = jax.jit(with_gradients(split))

    def on_the_pair(*arguments):
        # The mesh set around the jitted call, never inside a trace (JAX's `set_mesh` refuses one): the arm
        # runs as given (`as_given`), as `sharded`'s split arm does.
        with jax.set_mesh(MeshSpec(sequence=2).build(jax.devices()[:2])):
            return traced(*arguments)

    assert_as_exact(as_given(on_the_pair), jax.jit(with_gradients(whole("cudnn"))), draw,
                    f"cudnn inside the {exchange}", seeds=FEWEST_SEEDS,
                    truth_fn=with_gradients(whole("reference")))


# --------------------------------------------------------------------------
# The model, through the trainer
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Mamba-2: the conv and the scan split over the sequence axis
# --------------------------------------------------------------------------
