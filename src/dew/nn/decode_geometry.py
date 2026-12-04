"""A decode step's attention over the few query positions it holds: its query heads grouped as their key
head's positions (`grouped_query`), and jax.nn's xla attention reading a cache in its own layout
(`folded_attention`), which `dew.nn.attention` dispatches where cudnn does not run (`folds`)."""

import math

import jax
import jax.numpy as jnp

from .kernels import generation
from .precision import at_least_fp32, float32_einsum, operand_precision

FOLDED_PAIRS = 16
"""Most query positions times key heads `folded_attention` takes."""


def grouped_rows(query: jax.Array, kv_heads: int) -> jax.Array:
    """`query` `[B, T, H, D]` as `[B, T·G, KV, D]` over its `kv_heads` key heads, `G = H // KV`: row `t·G + g`
    query head `k·G + g` of position `t`, so a key head's query heads are rows of its one walk over its keys
    (a decode step's grouped query, which both decode kernels take, row 4135)."""
    batch, positions, heads, width = query.shape
    group = heads // kv_heads
    rows = query.reshape(batch, positions, kv_heads, group, width).transpose(0, 1, 3, 2, 4)
    return rows.reshape(batch, positions * group, kv_heads, width)


def ungrouped_rows(out: jax.Array, heads: int) -> jax.Array:
    """`grouped_rows`' inverse on an output `[B, T·G, KV, Dv]`: `[B, T, H, Dv]`."""
    batch, rows, kv_heads, width = out.shape
    group = heads // kv_heads
    shaped = out.reshape(batch, rows // group, group, kv_heads, width).transpose(0, 1, 3, 2, 4)
    return shaped.reshape(batch, rows // group, heads, width)


def folds(query, key, bias, mask, causal, sliding_window) -> bool:
    """Whether an xla call goes to `folded_attention`: on a GPU, a call of
    few query positions over keys of the query's heads, masked at most by a
    mask every head shares (key lengths are one), such as a decode step's
    grouped query (`grouped_query`) where cudnn does not run."""
    return (generation.backend() == 'gpu' and query.shape[-2] == key.shape[-2]
            and query.shape[-3] * key.shape[-2] <= FOLDED_PAIRS
            and (mask is None or (mask.ndim == 4 and mask.shape[1] == 1))
            and bias is None and not causal and sliding_window is None)


def folded_attention(query, key, value, mask=None):
    """jax.nn's xla attention for query `[B, T, N, D]` over keys and values
    `[B, S, N, D]` of the same heads, with every query head against every
    (key, head) pair, under a boolean `mask` `[B, 1, T | 1, S]` every head
    shares (key lengths come as the mask they mean, `with_key_lengths`).

    XLA's GPU products take each head's keys apart, so jax.nn's attention
    transposed the whole cache, keys and values, at every decode step where
    cudnn does not run: a tenth of Qwen3.5-0.8B's decode program at 128
    rows, its 256-wide heads. Here both products read the keys and values
    as `[B, S * N, D]`, their own layout, and the cross-head products are
    thrown away: N times the multiplications, of a step bound by reading
    the cache. The arithmetic is jax.nn's otherwise (fp32 logits of the
    operands, the scale after, an fp32 softmax of logits masked to -0.7
    times the largest fp32, probabilities in the value's dtype). Six layers
    of Qwen3.5's decode took 1.21 against 2.48 ms at 128 rows and 0.33
    against 0.47 at 32 on an RTX 4080 (docs/performance.md).
    """
    batch, positions, heads, width = query.shape
    keys = key.shape[-3]
    wide = at_least_fp32(query.dtype)
    logits = float32_einsum('bxd,byd->bxy', query.reshape(batch, positions * heads, width),
                            key.reshape(batch, keys * heads, width),
                            precision=operand_precision(query.dtype), preferred_element_type=wide)
    logits = jnp.diagonal(logits.reshape(batch, positions, heads, keys, heads), axis1=2, axis2=4)
    logits = logits * jnp.asarray(1 / math.sqrt(width), wide)  # [B, T, S, N]
    if mask is not None:
        valid = jnp.broadcast_to(mask[:, 0], (batch, positions, keys))[..., None]
        logits = jnp.where(valid, logits, jnp.asarray(-0.7 * jnp.finfo(jnp.float32).max, wide))
    probs = jax.nn.softmax(logits.astype(jnp.float32), axis=2).astype(value.dtype)
    # Each query head's probabilities over its own head's keys, zeros elsewhere.
    spread = jnp.moveaxis(probs, 3, 2)[..., None] * jnp.eye(heads, dtype=probs.dtype)[:, None, :]
    out = float32_einsum('bxy,byd->bxd', spread.reshape(batch, positions * heads, keys * heads),
                         value.reshape(batch, keys * heads, value.shape[-1]))
    return out.reshape(batch, positions, heads, value.shape[-1])


def grouped_query(attend, query, key, value):
    """`attend` over `query` `[B, T, N, D]` with each key head's `N // K` query heads as its query
    positions, `[B, T * N // K, K, D]` over the `K` key heads, and its output back in the query's
    layout: a decode step's lone query, whose heads read the same keys (key lengths alone end a
    row's), reads its key head's keys once a group. cuDNN otherwise padded the lone query to two
    positions and ran each query head on its own, 4.7% slower a layer at 64 rows for the same bits
    (docs/performance.md), and the decode kernel takes as many query heads as key heads
    (`decode_attention.SUPPORTS`)."""
    heads, kv_heads = query.shape[2], key.shape[-2]
    if heads == kv_heads:
        return attend(query, key, value)
    return ungrouped_rows(attend(grouped_rows(query, kv_heads), key, value), heads)
