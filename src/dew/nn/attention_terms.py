"""Terms an attention layer computes from its own input beside its queries, keys and values: a head's
max-L2 clip (`QKClip`), a query's log-ratio temperature (`log_ratio_scale`), and an input-conditioned
relative-position bias (`RelativeBias`), each general and each its own field of the attention mixer
(`dew.nn.mixers.attention.Attention`).
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from .precision import at_least_fp32, computed_einsum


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
    dtype, its derivatives JAX's of the formula at every order."""
    wide = at_least_fp32(x.dtype)
    x_wide = x.astype(wide) if scale is None else x.astype(wide) * scale.astype(wide)
    squared = jnp.sum(jnp.square(x_wide), axis=-1, keepdims=True)
    # A zero head's length is zero, its derivative there taken as the clip's (none: it lies in the clip's
    # constant region), where the square root's would be infinite times zero.
    held = squared > 0
    length = jnp.where(held, jnp.sqrt(jnp.where(held, squared, 1)), 0)
    return (x_wide * jnp.minimum(threshold / (length + eps), 1)).astype(x.dtype)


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
    `[B, H, Q, C]`, the one projection and lookup `relative_logits` and `relative_band` share."""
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
    states `states` `[B, Q, H, rank]` against `bank` `[rank, extent]`, its queries at `query_slots` and its
    keys at `key_slots`: a whole call's own tokens at their indices from the first key, or a cached block's
    queries at their own slots from each row's first (`offset`, `[B]`; a padded query's slot negative). Its
    band (`relative_band`) for the routes that read one, its writing out (`relative_logits`) for every
    other, each formed only where a route reads it."""

    states: jax.Array
    bank: jax.Array
    query_slots: jax.Array
    key_slots: jax.Array
    offset: jax.Array | None = None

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
        """The band about each query (`relative_band`), the keys at their indices: a whole call's queries at
        theirs, a cached block's at their slots."""
        if self.offset is None:
            return relative_band(self.states, self.bank, jnp.zeros((), jnp.int32))
        return relative_band(self.states, self.bank, self.offset, query_slots=self.query_slots)

    def dense(self, keys: int) -> jax.Array:
        """The bias written out over the call's `keys` (`relative_logits`), `[B, H, Q, K]`."""
        if self.key_slots.shape[-1] != keys:
            raise ValueError(f"a relative bias over {self.key_slots.shape[-1]} keys is written out over "
                             f"its own keys, not {keys}")
        return relative_logits(self.states, self.bank, self.query_slots, self.key_slots)


def relative_band(states: jax.Array, bank: jax.Array, offset: jax.Array,
                  query_slots: jax.Array | None = None):
    """`relative_logits`' bias as a band (`attention.BandBias`): each query's relative states `states` `[B, Q,
    H, rank]` against `bank` `[rank, extent]`, read at the query's place less each key's within its band and
    zero outside `[0, extent)`, the keys at their indices and each query at its index plus `offset` (`[]` or
    `[B]` int32: 0 for a prefill from the first key, a chunk's first place for a chunked one), or at its own
    slot (`query_slots` `[B, Q]`: a cached block's, from each row's first, `offset`; a padded query's
    negative, which reads nothing), each within its band where it lies within a `band.BAND_GROUP` of its
    row's first. Formed a `band.BAND_GROUP` of queries at a time, each group's `[B, H, BAND_GROUP, extent]`
    products gathered into its band and dropped, so no call holds every query's products beside the band
    they are read into (an Inkling 2 prefill's 32768 queries' would hold 3.2 GiB a layer beside it). A
    caller whose places are neither (counted places, `attention_key_positions`) takes `relative_logits`."""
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
    # Each query's place, a padded one's none (-1).
    places = (jnp.reshape(offset, (-1, 1)) + jnp.arange(queries, dtype=jnp.int32)[None, :]
              if query_slots is None else jnp.reshape(jnp.asarray(query_slots, jnp.int32), (-1, queries)))
    places = jnp.pad(places, ((0, 0), (0, groups * group - queries)), constant_values=-1)

    def banded(index):
        first = index * group
        rows = jax.lax.dynamic_slice_in_dim(padded, first, group, axis=1)
        at = jax.lax.dynamic_slice_in_dim(places, first, group, axis=1)
        # Column c's distance: the query's place less its key's (`band_origins`' origin plus c); a query at
        # no place reads nothing, whatever its band's origin.
        lead = at - jax.lax.dynamic_slice_in_dim(origins, first, group, axis=1)
        columns = jnp.arange(width, dtype=jnp.int32)[None, None, :]
        return _relative_read(rows, bank, jnp.where((at >= 0)[:, :, None], lead[:, :, None] - columns, -1))

    if groups == 0:
        return BandBias(jnp.zeros((batch, heads, 0, width), wide), offset, extent)
    by_group = jax.lax.map(banded, jnp.arange(groups))
    values = jnp.moveaxis(by_group, 0, 2).reshape(batch, heads, groups * group, width)[:, :, :queries]
    return BandBias(values, offset, extent)
