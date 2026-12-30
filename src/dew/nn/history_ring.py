"""A causal convolution's decode history as a ring (`kv_cache.RING`): each row's last few inputs, a token's at
its place in the row modulo the ring's slots, beside the row's count of tokens (its cursor). A step writes its
own token's entry where the cache holds it and reads the entries before it there. A history kept in order
moves by a token a step, so each step wrote it whole, and a scanned run's layer copied its own out of the
run's bank first.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from dew.mesh import inferred_like
from dew.nn.kv_cache import RING, Banked, CacheSpec, Opened, as_words, cursor, from_words, write_cache
from dew.nn.scatter import DROPPED


RING_DOCUMENTS = "history_ring_documents"
"""The document of each token a staged call kept for the ring beside it, where the call's are packed."""


def ring_spec(rows: int, slots: int, width: int, dtype: jax.typing.DTypeLike) -> CacheSpec:
    """The leaves of a ring of `slots` entries, each `width` wide in `dtype`, for `rows` rows: the ring and
    each row's count of the tokens written to it (`kv_cache.cache_positions`)."""
    return {RING: Opened((rows, slots, width), dtype), **cursor(rows)}


def _lies(ring: jax.Array | Banked) -> tuple[jax.Array, jax.Array | int | None]:
    """The array `ring` lies in, `[rows, slots, width]` or its run's bank of them, and its layer there."""
    return (ring.bank, ring.layer) if isinstance(ring, Banked) else (ring, None)


def read_ring(ring: jax.Array | Banked, places: jax.Array) -> jax.Array:
    """The entries `[rows, N, width]` at each row's `places` `[rows, N]`, each one of the last its ring holds;
    zero at a negative place, before the row's first token."""
    bank, layer = _lies(ring)

    def read(bank, places, layer):
        lead = () if layer is None else (layer,)
        held = jax.vmap(lambda row, at: row.at[(*lead, at)].get(mode="promise_in_bounds"),
                        in_axes=(len(lead), 0))(bank, places % bank.shape[-2])
        return jnp.where((places >= 0)[..., None], held, jnp.zeros((), bank.dtype))

    return inferred_like(read, places)(bank, places, layer)


def write_ring(ring: jax.Array | Banked, values: jax.Array, places: jax.Array) -> jax.Array | Banked:
    """`ring` with `values` `[rows, N, width]` at each row's `places` `[rows, N]`, fewer of them than its
    slots; a negative one is dropped."""
    bank, layer = _lies(ring)
    written = write_cache(bank, values, jnp.where(places >= 0, places % bank.shape[-2], -1), layer)
    return ring.replace(bank=written) if isinstance(ring, Banked) else written


def settled_ring(ring: jax.Array, values: jax.Array, before: jax.Array, kept: jax.Array,
                 documents: jax.Array | None = None) -> jax.Array:
    """`ring` `[*layers, rows, slots, width]` once each row keeps the first `kept` `[rows]` of the tokens a
    staged call (`kv_cache.staged`) fed it after the `before` `[rows]` it held: of their `values` `[*layers,
    rows, tokens, width]`, each row's real ones first (`linear.real_inputs`), the last its slots hold, each at
    its place. Of packed tokens, `documents` `[rows, tokens]`, the next call continues the last kept one's, so
    an entry of another is zero, those held before the call counting as the first token's, as a convolution's
    stream counts them (`linear._stream`)."""
    axis, slots = ring.ndim - 3, ring.shape[-2]
    at = jnp.arange(values.shape[-2], dtype=jnp.int32)
    lasting = (at < kept[:, None]) & (at >= kept[:, None] - slots)
    places = jnp.where(lasting, (before[:, None] + at) % slots, DROPPED)

    def put(ring, values, places):
        words = jax.vmap(
            lambda row, new, at: row.at[(*(slice(None),) * axis, at)].set(new, mode="drop"),
            in_axes=(axis, axis, 0), out_axes=axis)(as_words(ring), as_words(values), places)
        return from_words(words, ring.dtype)

    settled = inferred_like(put, ring)(ring, values.astype(ring.dtype), places)
    if documents is None:
        return settled
    # The token each slot holds, of the call's: the last at the slot of all the row's, one held before first.
    last = (before + kept)[:, None] - 1
    held = last - (last - jnp.arange(slots, dtype=jnp.int32)) % slots - before[:, None]
    owner = jnp.take_along_axis(documents, jnp.maximum(held, 0), axis=1)
    kept_last = jnp.take_along_axis(documents, jnp.maximum(kept - 1, 0)[:, None], axis=1)
    return jnp.where((owner == kept_last)[..., None], settled, jnp.zeros((), ring.dtype))
