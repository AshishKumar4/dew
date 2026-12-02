"""Terms an attention layer computes from its own input beside its queries, keys and values: a head's
max-L2 clip (`QKClip`), a query's log-ratio temperature (`log_ratio_scale`), and an input-conditioned
relative-position bias (`RelativeBias`), each general and each its own field of the attention mixer
(`dew.nn.mixers.attention.Attention`; theme M71).
"""

from __future__ import annotations

import dataclasses
import functools
import string

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from .binades import as_plain, balanced, largest_binade, normal, ranged_product
from .derivatives import Protected, contracted, declared_tangent, surrogate
from .precision import at_least_fp32, computed_einsum, power2


@dataclasses.dataclass(frozen=True)
class QKClip:
    """Each query and key head's length clipped to at most `threshold`: `x * min(threshold / (||x|| +
    eps), 1)` in at least fp32, rounded back, queries first multiplied by a learned scale a head channel
    where `query_scale` (`q_clip_scale`, at ones), keys not (Inkling 2's attention,
    modeling_inkling2_loop.py:185-197). It sits where a head norm (`MixerContext.qk_norm`) would, after the
    projections and before any rotation, and stands in for one: a layer takes one or the other."""

    threshold: float
    query_scale: bool = True
    eps: float = 1e-6

    def __post_init__(self):
        if not self.threshold > 0 or not self.eps > 0:
            raise ValueError(f"a clip's threshold and epsilon are positive, got {self.threshold}, {self.eps}")


def clipped(x: jax.Array, threshold: float, eps: float, scale: jax.Array | None = None) -> jax.Array:
    """`x` `[..., D]` times `scale` `[..., D]` where given, its last axis's L2 length clipped to at most
    `threshold` (`QKClip`): `x * min(threshold / (|x| + eps), 1)`, in at least fp32 and returned in `x`'s
    dtype. A head whose D squares' sum cannot overflow, past which its largest component lies beyond 2^cut
    (`_bound`), computes the formula as written, its derivatives JAX's of it at every order; a larger one
    (row 13137: 1e20's square is fp32's infinity) takes its length over a scaled copy (`_giant`). Each
    branch reads the other's head as zero, so neither's derivative reaches the other's."""
    wide = at_least_fp32(x.dtype)
    x_wide = x.astype(wide) if scale is None else x.astype(wide) * scale.astype(wide)
    cut = _bound(x_wide)
    giant = jax.lax.stop_gradient(jnp.max(jnp.abs(x_wide), axis=-1, keepdims=True) > 2.0 ** cut)
    ordinary = jnp.where(giant, 0, x_wide)
    squared = jnp.sum(jnp.square(ordinary), axis=-1, keepdims=True)
    # A zero head's length is zero, its derivative there taken as the clip's (none: it lies in the clip's
    # constant region), where the square root's would be infinite times zero.
    held = squared > 0
    length = jnp.where(held, jnp.sqrt(jnp.where(held, squared, 1)), 0)
    plain = ordinary * jnp.minimum(threshold / (length + eps), 1)
    # A giant head's scale `s` = 2^(cut - maxexp), a power of two whose reciprocal is normal, so its scaled
    # copy's largest is at most 2^cut; 1 for the other branch's zero head.
    reduced = jnp.asarray(2.0 ** (cut - jnp.finfo(wide).maxexp), wide)
    factor = jnp.where(giant, reduced, jnp.asarray(1, wide))
    clipped_giant = _giant(jnp.where(giant, x_wide, 0), factor, threshold, eps)
    return jnp.where(giant, clipped_giant, plain).astype(x.dtype)


def _bound(x: jax.Array) -> int:
    """`cut` = (maxexp - bits(D)) // 2 - 1 of `x`'s dtype and width D: the exponent of the largest component
    whose head's D squares sum within range."""
    return (jnp.finfo(x.dtype).maxexp - x.shape[-1].bit_length()) // 2 - 1


def _scaled(x: jax.Array, factor: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A giant head's scaled copy `y = x s` (`clipped`'s `factor`) and `|y|`."""
    scaled = x * factor
    squared = jnp.sum(jnp.square(scaled), axis=-1, keepdims=True)
    held = squared > 0
    return scaled, jnp.where(held, jnp.sqrt(jnp.where(held, squared, 1)), 0)


def _giant_primal(x: jax.Array, factor: jax.Array, threshold: float, eps: float) -> jax.Array:
    """A giant head's clip (`clipped`): its gain `g = min(threshold s / (|y| + eps s), 1)` over its scaled
    length (`_scaled`) times `x` itself where `g` is normal, so a small component beside a large one is
    kept; where it is subnormal (a head near the largest under a small threshold, which XLA's products
    flush to zero), `y * min(threshold / (|y| + eps s), 1 / s)`, the same clip with no factor below normal.
    Its derivative is the formula's (`_giant_jvp`), no product of the head and a tangent forming at the
    head's scale."""
    scaled, length = _scaled(x, factor)
    denominator = length + eps * factor
    gain = jnp.minimum(threshold * factor / denominator, 1)
    # Clipped where the gain is subnormal: the scaled head times `threshold / (|y| + eps s)` where that is
    # normal, else over its scaled length first (at most 1) and then the threshold, so no factor below
    # normal forms first.
    tiny = jnp.finfo(x.dtype).tiny
    quotient = threshold / denominator
    small = jnp.where(quotient >= tiny, scaled * quotient, (scaled / denominator) * threshold)
    return jnp.where(gain >= tiny, x * gain, small)


def _plain_share(eps: jax.Array, factor: jax.Array, denominator: jax.Array) -> jax.Array:
    return eps * factor / denominator


def _exact_share(eps: jax.Array, factor: jax.Array, denominator: jax.Array) -> jax.Array:
    # The plain quotient where its scaled epsilon and the quotient are both normal; a subnormal `eps s`,
    # rounded before its division, the balanced one's (row 13260's review).
    plain = _plain_share(eps, factor, denominator)
    return jnp.where(normal(eps * factor) & normal(plain), plain,
                     balanced(eps, (factor,), (denominator,)))


def _ranged_share(eps: jax.Array, factor: jax.Array, denominator: jax.Array) -> jax.Array:
    return ranged_product((eps, factor, denominator), (1, 1, -1))


_epsilon_share = contracted("test_a_giant_heads_clip_holds_every_order")(
    surrogate(_exact_share, as_plain(_ranged_share), symbolic_zeros=True))
"""A giant head's epsilon share `eps s / (|y| + eps s)` (`_giant_jvp`): valued range-safe, every operand of
its balanced quotient held (no derivative is taken of a surrogate's value), differentiated as a ranged
product (`binades.ranged_product`), its derivative in the length live at every order (rows 13260, 13232)."""


def _giant_jvp(threshold: float, eps: float, primals, tangents):
    """The clip's derivative, a symmetric map of the tangent (`_giant_map`, its own transpose, so reverse mode
    evaluates the same expression: `generation.linear_map`): unclipped, the tangent itself; else `g ((dx -
    u (u . dx)) + u (u . dx) ((1 - c) + c eps s / (|y| + eps s)))` of the head's direction `u = y / |y|`, the
    share `c` of the ratio's derivative `min` takes (JAX's: all where it clips, half at a tie), the radial
    part kept apart so epsilon's share survives where `|y| / (|y| + eps s)` rounds to 1. The scale is constant
    (no tangent). Its contract: the first derivative finite and exact across the format's range, the head's
    and the seed's at any size (`_giant_map`: the seed over its head's largest binade, which is set back last
    with the gain), but for a component or a product of terms below the normal range relative to the head
    (`2^-126` of its largest in fp32), which flushes as any norm of a scaled head does (row 13152); every
    higher order the map's ranged form's (`_giant_ranged`, row 13232)."""
    from .kernels.generation import linear_map

    (x, factor), (tangent, _) = primals, tangents
    scaled, length = _scaled(x, factor)
    denominator = length + eps * factor
    ratio = threshold * factor / denominator
    share = jnp.where(ratio < 1, 1.0, jnp.where(ratio == 1, 0.5, 0.0)).astype(x.dtype)
    # Epsilon's relative share `eps s / (|y| + eps s)`: its plain quotient where that is normal, else over
    # the operands' significands (`binades.balanced`: `eps s` alone may be subnormal where the share is not,
    # epsilon 2^-62 beside a head 2^62), differentiated as a ranged product, so its derivative in the length
    # is live (row 13260).
    radial_share = (1 - share) + share * _epsilon_share(jnp.full_like(denominator, eps), factor, denominator)
    residuals = (scaled / jnp.where(length > 0, length, 1), radial_share, ratio,
                 jnp.full_like(denominator, threshold), factor, denominator)
    return _giant(x, factor, threshold, eps), linear_map(_giant_apply, _giant_apply, residuals, tangent,
                                                          traced_tangent=True)


def _giant_apply(residuals, tangent):
    return _giant_map(*residuals, tangent)


def _giant_value(direction, radial_share, ratio, threshold, factor, denominator, tangent):
    """`_giant_map`'s value: the seed over its head's largest binade (`binades.largest_binade`, exact, so its
    projection `u . dx` and its parts stay in range whatever its size: four seeds `2^127` along four channels
    of a head, row 13232's (d); `[-7/4, 5/4, 5/4, 5/4] 2^127`'s `dx - u (u . dx)`, its (f)), its part across
    the head `t_k sum_{j != k} u_j^2 - u_k sum_{j != k} u_j t_j` (`_others`: `1 - u_k^2` taken as the other
    components' squares, which keep it where `u_k` rounds near one, `[2^62, 2^42, ...]` along its first axis,
    its (g)) and its part along it weighed by its share, then the gain applied and the binade set back at
    once over the operands' significands (`binades.balanced`): `g` where it is normal, else `threshold s /
    (|y| + eps s)` as its factors (four channels of `2^127` under 2, a tangent `2^127` across: row 13169). An
    entry the binade takes below the normal range keeps its own part across at its own scale (`2^-30` beside
    `2^127` across a head is `2^-30 g`). A non-finite seed's own product, IEEE's."""
    exponent = largest_binade(tangent)
    seed = power2(tangent, -exponent)
    lost = tangent - power2(seed, exponent)
    others = _others(direction * direction)
    along = direction * jnp.sum(direction * seed, axis=-1, keepdims=True)
    kept = (seed * others - direction * _others(direction * seed)) + along * radial_share
    gain = jnp.minimum(ratio, 1)
    whole = normal(gain)
    finite = jnp.isfinite(kept) & jnp.isfinite(lost)
    multipliers = (jnp.where(whole, gain, threshold), jnp.where(whole, 1, factor))
    divisors = (jnp.where(whole, 1, denominator),)
    landed = balanced(jnp.where(finite, kept, 0), multipliers, divisors, exponent=exponent)
    apart = balanced(jnp.where(finite, lost * others, 0), multipliers, divisors)
    joined = jnp.where(apart == 0, landed, landed + apart)
    return jnp.where(ratio > 1, tangent, jnp.where(finite, joined, kept * gain))


def _others(values: jax.Array) -> jax.Array:
    """Each entry's sum of the other entries along the last axis: the running sums before it and after it,
    no own term subtracted."""
    axis = values.ndim - 1
    shifted = [(0, 0)] * axis
    before = jnp.pad(jax.lax.cumsum(values, axis)[..., :-1], [*shifted, (1, 0)])
    after = jnp.pad(jax.lax.cumsum(values, axis, reverse=True)[..., 1:], [*shifted, (0, 1)])
    return before + after


def _giant_ranged(direction, radial_share, ratio, threshold, factor, denominator, tangent):
    """`_giant_map` as one scaled contraction (`scaled_contraction.contract`), whose derivatives it takes:
    the gain times `t_k sum_{j != k} u_j^2 - u_k sum_{j != k} u_j t_j + c u_k sum_j u_j t_j`
    (`_giant_value`'s, the radial share `c`), the seed one operand (its own part through the identity) and
    every factor apart from its binade, the terms landed once, so a derivative of the map in its operands or
    its seed (a higher order of the clip) forms no term past the range its sum does not reach (row 13232). The
    gain clipping `threshold s / (|y| + eps s)` as its factors; at a tie the min's, one, its derivative half
    the ratio's (JAX's); unclipped the seed itself."""
    from .kernels.templates.scaled_contraction import contract

    clipping = ratio < 1
    numerator = jnp.where(clipping, threshold, jnp.where(ratio == 1, 0.5 * (ratio + 1), 1))
    gains = tuple(operand[..., 0] for operand in (numerator, jnp.where(clipping, factor, 1),
                                                   jnp.where(clipping, denominator, 1)))
    width = tangent.shape[-1]
    identity = jnp.eye(width, dtype=tangent.dtype)
    mapped = contract(_giant_form(tangent.ndim), *gains, radial_share[..., 0], direction, direction,
                      _others(direction * direction), tangent, identity, 1 - identity)
    return jnp.where(ratio > 1, tangent, mapped)


@functools.cache
def _giant_form(rank: int):
    """`_giant_ranged`'s form over a head of `rank` axes, the last `k` and again `j`: the gain's factors, the
    radial share, `u_k`, `u_j`, `sum_{j != k} u_j^2` at `k`, `t_j`, the identity and the off-diagonal ones
    `[k, j]`."""
    from .kernels.templates.scaled_contraction import Form

    rows, k, j = string.ascii_letters[:rank - 1], string.ascii_letters[rank - 1], string.ascii_letters[rank]
    gain = ((0, 1), (1, 1), (2, -1))
    terms = ((1, ((*gain, (6, 1), (8, 1), (7, 1)),)),
             (-1, ((*gain, (4, 1), (9, 1), (5, 1), (7, 1)),)),
             (1, ((*gain, (3, 1), (4, 1), (5, 1), (7, 1)),)))
    subscripts = (rows, rows, rows, rows, rows + k, rows + j, rows + k, rows + j, k + j, k + j)
    return Form(subscripts, terms, rows + k)


_giant_map = contracted("test_a_giant_heads_clip_holds_every_order")(
    surrogate(_giant_value, as_plain(_giant_ranged), symbolic_zeros=True))
"""The giant clip's derivative map (`_giant_jvp`), valued at the seed's binade (`_giant_value`) and
differentiated as its ranged form (`_giant_ranged`) at every order."""


_giant = contracted("test_a_giant_heads_clip_holds_every_order")(
    declared_tangent(Protected(), _giant_primal, _giant_jvp, nondiff_argnums=(2, 3)))
"""A giant head's clip (`_giant_primal`) and its derivative's rule (`_giant_jvp`), as their numerics need
them written."""


def log_ratio_scale(positions, floor: float, scale: float, *, dtype: DTypeLike) -> jax.Array:
    """A query's multiplier at each absolute position `p`, `1 + scale * log(max((p + 1) / floor, 1))` in
    `dtype`: 1 through position `floor - 1`, then growing with the log of the length past it (Inkling 2's
    global layers, modeling_inkling2_loop.py:199-229), where Llama 4's floors the ratio and adds one
    (`temperature_scale`)."""
    positions = jnp.asarray(positions, dtype)
    return 1.0 + scale * jnp.log(jnp.maximum((positions + 1.0) / floor, 1.0))


@dataclasses.dataclass(frozen=True)
class RelativeBias:
    """A relative-position bias each query computes from its own input: `rank` states a head, projected
    from the query's input (`relative`), times a learned scale a head and state (`relative_scale`, at
    ones), clipped to `clip` where given (`clipped`) and scaled by the query's temperature where
    `temperature`, against a learned `[rank, extent]` bank (`relative_bank`, at zeros), read at the
    query's distance from each key (its place less the key's) and zero outside `[0, extent)` (Inkling 2,
    modeling_inkling2_loop.py:231-262). It enters the logits as a `[B, H, Q, K]` dense bias in at least fp32
    beside the call's own (`AttentionMetadata.position_bias`), O(Q K) memory at a prefill: a bias the fused
    kernels take where they take a dense one, the reference's elsewhere."""

    rank: int
    extent: int
    clip: float | None = None
    temperature: bool = False

    def __post_init__(self):
        if self.rank < 1 or self.extent < 1 or (self.clip is not None and not self.clip > 0):
            raise ValueError(f"a relative bias holds a positive rank, extent and clip, got {self}")


def relative_logits(states: jax.Array, bank: jax.Array, query_places: jax.Array, key_places: jax.Array,
                    ) -> jax.Array:
    """The bias `[B, H, Q, K]` in at least fp32 of each query's relative states `states` `[B, Q, H, rank]`
    against `bank` `[rank, extent]`, read at the query's place less each key's (`query_places` `[B, Q]` or
    `[Q]`, `key_places` `[B, K]` or `[K]`) and zero outside `[0, extent)` (`RelativeBias`)."""
    queries, keys = jnp.atleast_2d(query_places), jnp.atleast_2d(key_places)
    return _relative_read(states, bank, (queries[:, :, None] - keys[:, None, :]).astype(jnp.int32))


def _relative_read(states: jax.Array, bank: jax.Array, distance: jax.Array) -> jax.Array:
    """Each query's relative states `states` `[B, Q, H, rank]` against `bank` `[rank, extent]` in at least
    fp32, read at each of its columns' `distance` `[B or 1, Q, C]` (int32) and zero outside `[0, extent)`:
    `[B, H, Q, C]`, the one projection and lookup `relative_logits` and `relative_band` share (row 13256)."""
    extent = bank.shape[-1]
    wide = at_least_fp32(jnp.result_type(states, bank))
    profile = computed_einsum("bqhr,re->bhqe", states, bank, dtype=wide)
    index = jnp.broadcast_to(jnp.clip(distance, 0, extent - 1)[:, None],
                             (profile.shape[0], profile.shape[1], *distance.shape[1:]))
    read = jnp.take_along_axis(profile, index, axis=-1)
    return jnp.where(((distance >= 0) & (distance < extent))[:, None], read, jnp.zeros((), wide))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RelativeTerms:
    """A relative bias in both the forms a route may take (`attention.RouteBias`): each query's relative
    states `states` `[B, Q, H, rank]` against `bank` `[rank, extent]`, its queries and keys at their
    indices from the first key (a whole call's own tokens, `query_slots` and `key_slots` their slots):
    its band (`relative_band`) for the template, its writing out (`relative_logits`) for every other
    route, each formed only where a route reads it (row 13503)."""

    states: jax.Array
    bank: jax.Array
    query_slots: jax.Array
    key_slots: jax.Array

    @property
    def shape(self) -> tuple[int, ...]:
        """Its band's shape, `[B, H, Q, band_width(extent)]`, as the band would hold it (`BandBias.shape`)."""
        from .kernels.templates import band

        batch, queries, heads, _ = self.states.shape
        return batch, heads, queries, band.band_width(self.bank.shape[-1])

    @property
    def dtype(self) -> jnp.dtype:
        """Its band's dtype: at least fp32 (`relative_band`)."""
        return at_least_fp32(jnp.result_type(self.states, self.bank))

    def band(self):
        """The band about each query (`relative_band`), the keys at their indices."""
        return relative_band(self.states, self.bank, jnp.zeros((), jnp.int32))

    def dense(self, keys: int) -> jax.Array:
        """The bias written out over the call's `keys` (`relative_logits`), `[B, H, Q, K]`."""
        if self.key_slots.shape[-1] != keys:
            raise ValueError(f"a relative bias over {self.key_slots.shape[-1]} keys is written out over "
                             f"its own keys, not {keys}")
        return relative_logits(self.states, self.bank, self.query_slots, self.key_slots)


def relative_band(states: jax.Array, bank: jax.Array, offset: jax.Array):
    """`relative_logits`' bias as a band (`attention.BandBias`): each query's relative states `states` `[B, Q,
    H, rank]` against `bank` `[rank, extent]`, read at the query's place less each key's within its band and
    zero outside `[0, extent)`, the keys at their indices and each query at its index plus `offset` (`[]` or
    `[B]` int32: 0 for a prefill from the first key, a chunk's first place for a chunked one). Formed a
    `band.BAND_GROUP` of queries at a time, each group's `[B, H, BAND_GROUP, extent]` products gathered
    into its band and dropped, so no call holds every query's products beside the band they are read into
    (an Inkling 2 prefill's 32768 queries' would hold 3.2 GiB a layer beside it). A caller whose places are
    not their indices so (counted places, `attention_key_positions`) takes `relative_logits`."""
    from .attention import BandBias
    from .kernels.templates import band

    batch, queries, heads, _ = states.shape
    extent = bank.shape[-1]
    wide = at_least_fp32(jnp.result_type(states, bank))
    width = band.band_width(extent)
    group = max(1, min(queries, band.BAND_GROUP))
    groups = -(-queries // group)
    padded = jnp.pad(states, ((0, 0), (0, groups * group - queries), (0, 0), (0, 0)))
    offset = jnp.asarray(offset, jnp.int32)
    origins = band.band_origins(offset, groups * group, extent)
    places = jnp.reshape(offset, (-1, 1))

    def banded(index):
        first = index * group
        rows = jax.lax.dynamic_slice_in_dim(padded, first, group, axis=1)
        # Column c's distance: the query's place less its key's (`band_origins`' origin plus c).
        queries_at = first + jnp.arange(group, dtype=jnp.int32)
        lead = places + queries_at[None, :] - jax.lax.dynamic_slice_in_dim(origins, first, group, axis=1)
        columns = jnp.arange(width, dtype=jnp.int32)[None, None, :]
        return _relative_read(rows, bank, lead[:, :, None] - columns)

    if groups == 0:
        return BandBias(jnp.zeros((batch, heads, 0, width), wide), offset, extent)
    by_group = jax.lax.map(banded, jnp.arange(groups))
    values = jnp.moveaxis(by_group, 0, 2).reshape(batch, heads, groups * group, width)[:, :, :queries]
    return BandBias(values, offset, extent)
