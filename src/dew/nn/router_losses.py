"""What a mixture's routers say of its load, read by the objective that trains it (`dew.objectives.routing`):
the statistics a pool of routed positions adds up, DeepSeek V2's balance losses of them, and the move of a
router's bias toward its less chosen experts."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from .precision import widened
from .scatter import sum_sequence


@struct.dataclass
class RouterMoments:
    """Additive routed-position statistics for load-times-score loss."""
    scores: jax.Array
    counts: jax.Array
    positions: jax.Array
    top_k: int = struct.field(pytree_node=False)


def global_router_loss(stats: RouterMoments, alpha: float) -> jax.Array:
    """DeepSeek V2 auxiliary loss for each pool of routed positions."""
    scores = widened(stats.scores)
    positions = jax.lax.stop_gradient(stats.positions.astype(scores.dtype))
    counts = jax.lax.stop_gradient(stats.counts.astype(scores.dtype))
    denominator = jnp.where(positions > 0, positions, 1) ** 2 * stats.top_k
    return alpha * scores.shape[-1] * jnp.sum(counts * scores, axis=-1) / denominator


def sequence_router_moments(scores: jax.Array, indices: jax.Array, valid: jax.Array,
                            documents: jax.Array | None = None, *,
                            max_segments: int | None = None) -> RouterMoments:
    """Each document's router moments over its real queries."""
    rows, length, experts = scores.shape
    scores = widened(scores)
    segments = (1 if documents is None else length) if max_segments is None else max_segments
    documents = jnp.ones((rows, length), jnp.int32) if documents is None else documents

    def moments(row_scores, row_indices, row_valid, row_docs):
        row_owners = jnp.where(row_valid & (row_docs != 0), row_docs - 1, segments)
        summed = jax.ops.segment_sum(jnp.where(row_valid[:, None], row_scores, 0), row_owners, segments)
        counts = jnp.zeros((segments, experts), scores.dtype).at[row_owners[:, None], row_indices].add(
            row_valid[:, None].astype(scores.dtype), mode="drop")
        positions = jax.ops.segment_sum(row_valid.astype(scores.dtype), row_owners, segments)
        return summed, counts, positions

    summed, counts, positions = sum_sequence(
        lambda s, i, v, d: jax.vmap(moments)(s, i, v, d), scores, indices, valid, documents)
    return RouterMoments(summed, counts, positions, indices.shape[-1])


def sequence_router_losses(scores: jax.Array, indices: jax.Array, alpha: float) -> jax.Array:
    """One DeepSeek V2 balance loss per intact sequence (arXiv 2405.04434, section 2.1.4)."""
    stats = sequence_router_moments(scores, indices, jnp.ones(scores.shape[:2], bool))
    return global_router_loss(stats, alpha)[:, 0]


def load_balance_update(counts: jax.Array, rate: jax.typing.ArrayLike) -> jax.Array:
    """Bias displacement from nonnegative per-expert counts.

    Integer counts must individually fit their dtype; their total need not.
    """
    if jnp.issubdtype(counts.dtype, jnp.integer):
        # Narrow count elements do not imply a narrow expert-count divisor.
        minimum = jnp.uint32 if jnp.issubdtype(counts.dtype, jnp.unsignedinteger) else jnp.int32
        counts = counts.astype(jnp.promote_types(counts.dtype, minimum))
        # Partial sums are represented divided by the expert count. Their
        # quotients never exceed the largest count, even when the total does.
        divisor = counts.size
        quotients, remainders = jnp.divmod(counts, divisor)

        def combine(left, right):
            quotient, remainder = left
            other_quotient, other_remainder = right
            gap = divisor - other_remainder
            carry = remainder >= gap
            remainder = jnp.where(carry, remainder - gap, remainder + other_remainder)
            return quotient + other_quotient + carry.astype(counts.dtype), remainder

        zero = jnp.zeros((), counts.dtype)
        average, remainder = jax.lax.reduce(
            (quotients, remainders), (zero, zero), combine, dimensions=(0,))
        direction = jnp.where(counts > average, -1,
                              jnp.where((counts < average) | (remainder > 0), 1, 0))
    else:
        direction = jnp.sign(jnp.sum(counts) / counts.size - counts)
    return jnp.asarray(rate) * direction
