"""A looped pass's differential attention against its reference (`Reference`, `ReadsReference`): each of a
call's heads paired with its reference's so one attention reads both (`paired_heads`, a logit bias alike,
`paired_bias`), and the pairs taken apart into each own head less its reference's (`differenced`)."""

import jax
import jax.numpy as jnp

from dew.nn.inputs import REFERENCE_START
from dew.nn.precision import at_least_fp32


def paired_heads(own: jax.Array, reference: jax.Array, *, axis: int = -2) -> jax.Array:
    """`own`'s heads on `axis` and `reference`'s (each `H`) as one `2H` of them, each own head `h` beside its
    reference's (`2h`, `2h + 1`), so one attention reads both: grouped-query attention reads a pair at its
    head's key/value head (`2h + s` of `2H / kv_heads` a group, `h` of `H / kv_heads`), and heads split over
    devices (an explicit tensor axis, whatever their key/value heads) keep each pair on its head's device
    (`ReadsReference`, `differenced` taking them apart)."""
    axis %= own.ndim
    paired = jnp.stack([own, reference], axis=axis + 1)
    return paired.reshape(*own.shape[:axis], 2 * own.shape[axis], *own.shape[axis + 1:])


def paired_bias(bias: jax.Array) -> jax.Array:
    """A logit bias `[..., H, Q, K]` over a call's heads as its paired heads read it (`paired_heads`): a
    head's bias its own head's and its reference's alike, a bias every head shares (a head axis of one, or
    none) as it is."""
    if bias.ndim < 3 or bias.shape[-3] == 1:
        return bias
    return paired_heads(bias, bias, axis=-3)


def differenced(attention: jax.Array, strength: jax.Array) -> jax.Array:
    """`attention` `[B, S, 2H, Dv]` of paired heads (`paired_heads`) as each of its own heads `M` less `λ`
    (`strength` `[B, S, H]`) times its reference's `R`, over `1 - λ₀` (`REFERENCE_START`), in at least fp32,
    rounded once: `M + (λ₀ M - λ R) / (1 - λ₀)`, its own heads exactly where the reference reads as they do
    and `λ` is `λ₀`; split over devices as its heads are."""
    batch, length, heads, width = attention.shape
    pairs = attention.reshape(batch, length, heads // 2, 2, width)
    wide = at_least_fp32(attention.dtype)
    own, reference = (pairs[:, :, :, half].astype(wide) for half in (0, 1))
    start = jnp.asarray(REFERENCE_START, wide)
    moved = (start * own - strength.astype(wide)[..., None] * reference) / (1 - start)
    return (own + moved).astype(attention.dtype)
