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

from .kernels.templates.hooks import Side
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
    modeling_inkling2_loop.py:231-262). It enters the logits in at least fp32 beside the call's own
    (`AttentionMetadata.position_bias`), in the form its route reads (`RelativeTerms`), a `[B, H, Q, K]` dense
    bias where it reads no other."""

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
    `[B, H, Q, C]`, the one projection and lookup every form of the bias shares. A query's heads read one
    distance a column, so its lookup takes them together: XLA writes a gather's index out over every entry
    and axis it names, 48 GiB of it over the heads of 64 prompts of 512 tokens in a cache of 4096."""
    extent = bank.shape[-1]
    wide = at_least_fp32(jnp.result_type(states, bank))
    profile = computed_einsum("bqhr,re->bhqe", states, bank, dtype=wide)
    places = jnp.broadcast_to(distance, (profile.shape[0], *distance.shape[1:]))
    # A query's heads `[H, extent]` at its columns' one distance each.
    heads = jax.vmap(lambda each, at: jnp.take(each, at, axis=-1, mode="clip"), in_axes=(1, 0), out_axes=1)
    read = jax.vmap(heads)(profile, places)
    return jnp.where(((distance >= 0) & (distance < extent))[:, None], read, jnp.zeros((), wide))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RelativeTerms:
    """A relative bias in each form a route may take, formed only where one reads it: each query's relative
    states `states` `[B, Q, H, rank]` against `bank` `[rank, extent]`, its queries and keys at `query_slots`
    and `key_slots`. A whole call's own tokens lie at their indices from the first key, and any route takes
    them (`attention.RouteBias`): its band (`relative_band`) the template, its writing out
    (`relative_logits`) every other. A cached call's queries `[B, Q]` lie at their rows' slots of the cache,
    its keys, and its one launch over them reads `sides` (`KVStore.attend_rows`)."""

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

    def sides(self) -> tuple[Side, ...]:
        """The bias as a cached call's score hook reads it a tile at a time (`template.Biased`): the band
        about each query's slot and the band's origins (`band.slot_origins`, `Kind.BAND`), or, in a cache of
        no more slots than a band's columns, the bias written out over them (`Kind.TILE`)."""
        from .kernels.templates import attention as template, band

        extent, slots = self.bank.shape[-1], self.query_slots
        width = band.band_width(extent)
        if self.key_slots.shape[-1] <= width:
            return (Side(self.dense(self.key_slots.shape[-1]), template.Kind.TILE),)
        origins = band.slot_origins(slots, extent)
        columns = jnp.arange(width, dtype=jnp.int32)
        values = _relative_read(self.states, self.bank, (slots - origins)[:, :, None] - columns)
        return Side(values, template.Kind.BAND), Side(origins[:, None], template.Kind.QUERY)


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
