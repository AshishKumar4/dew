"""A band of keys about each query (kernel-templates.md row 58): its geometry, the columns a query's band
holds and the key each one's column 0 is, and its tiles as a launch reads them, a `Kind.BAND` side
operand's (`attention.Kind`) and an input-conditioned relative bias's (`dew.nn.attention.BandBias`)."""

import jax
import jax.numpy as jnp

from dew.nn.kernels.templates.axes import whole

BAND_GROUP = 768
"""The queries one band origin serves (`band_origins`): a multiple of every program's query rows a launch
of the template holds (64 to 256: one to three 64-row consumers, two 128-row ones), so a tile of a band
reads one rectangle whatever launch reads it."""

BAND_ALIGN = 256
"""What a band's origins are whole multiples of (`band_origins`): every key tile the template's launches
walk (16 to 256 keys), so a band's column of a key tile is a whole tile of it."""


def band_width(extent: int) -> int:
    """The columns a band of `extent` holds a query (`band_origins`): every key within `extent` of each query
    of a `BAND_GROUP`, from the group's origin, in whole `BAND_ALIGN`s."""
    return whole(BAND_GROUP + extent + BAND_ALIGN - 2, BAND_ALIGN)


def band_origins(offset: jax.Array, queries: int, extent: int) -> jax.Array:
    """The key each query's band column 0 holds, `[B or 1, Q]` int32: of query `q` in group `g` (`q //
    BAND_GROUP`), the last whole `BAND_ALIGN` at or before `offset + g BAND_GROUP - (extent - 1)`, where
    `offset` (`[]` or `[B]`) is a query's place less its index, the key it is at (0 for a prefill from the
    first key, a chunk's first place for a chunked one). Column `c` of query `q`'s band is key `origin + c`;
    every key from `extent - 1` before the query's place through its place is within its `band_width`."""
    groups = (jnp.arange(queries, dtype=jnp.int32) // BAND_GROUP) * BAND_GROUP
    return _origins(jnp.reshape(jnp.asarray(offset, jnp.int32), (-1, 1)) + groups[None, :], extent)


def _origins(firsts: jax.Array, extent: int) -> jax.Array:
    """The key column 0 holds of the band of a group whose first query is at key `firsts` (int32): the last
    whole `BAND_ALIGN` at or before the first key that query's `extent` reaches."""
    return jnp.floor_divide(firsts - (extent - 1), BAND_ALIGN) * BAND_ALIGN


def slot_origins(slots: jax.Array, extent: int) -> jax.Array:
    """`band_origins` `[B, Q]` of queries each at a slot of its own, `slots` `[B, Q]` int32: a row's in order,
    each a slot past the one before it, and -1 at a padding query, which reads no key. A group's origin is its
    first real query's, whose slots span the group's queries at most, so each one's `extent` keys lie in its
    `band_width`."""
    rows, queries = slots.shape
    groups = -(-queries // BAND_GROUP)
    last = jnp.iinfo(jnp.int32).max
    held = jnp.pad(jnp.where(slots >= 0, slots, last), ((0, 0), (0, groups * BAND_GROUP - queries)),
                   constant_values=last)
    firsts = jnp.min(held.reshape(rows, groups, BAND_GROUP), axis=-1)
    origins = _origins(jnp.where(firsts == last, 0, firsts), extent)
    return jnp.repeat(origins, BAND_GROUP, axis=1)[:, :queries]


def band_read(rows: jax.Array, origins: jax.Array, keys: jax.Array) -> jax.Array:
    """A band's entries at `keys` (int32 key indices `[..., K]`): each query's `rows` `[..., Q, Kb]` read at
    each key's column from its origin (`origins` `[..., Q]`, column 0's key), zero for a key past its band.
    Every reader that writes a band out over keys reads it so: the dense call's (`band_dense`), the
    reference's per head and the portable mainloop's tiles."""
    width = rows.shape[-1]
    column = keys[..., None, :] - origins[..., :, None].astype(jnp.int32)
    inside = (column >= 0) & (column < width)
    read = jnp.take_along_axis(rows, jnp.clip(column, 0, width - 1), axis=-1)
    return jnp.where(inside, read, jnp.zeros((), read.dtype))


def band_dense(values: jax.Array, offset: jax.Array, extent: int, keys: int) -> jax.Array:
    """A band's `values` `[B or 1, H or 1, Q, band_width(extent)]` (`band_origins`) written out over `keys`,
    `[B or 1, H or 1, Q, K]`: each key in a query's band its column's value, every other key's zero
    (`band_read`)."""
    rows, heads, queries, width = values.shape
    origins = band_origins(offset, queries, extent)
    # The rows the values and the origins broadcast to: a row of either broadcasts, none of either is none.
    batch = jnp.broadcast_shapes((rows,), (origins.shape[0],))[0]
    return band_read(jnp.broadcast_to(values, (batch, heads, queries, width)),
                     jnp.broadcast_to(origins[:, None], (batch, heads, queries)),
                     jnp.arange(keys, dtype=jnp.int32))


def band_column(origin: jax.Array, k_first, keys: int | jax.Array, width: int) -> tuple[jax.Array, jax.Array]:
    """A key tile of `keys` keys from `k_first`'s column in a band of `width` columns whose column 0 is key
    `origin` (`band_origins`), clamped within the band, and whether the tile lies within it: origins and
    widths whole `BAND_ALIGN`s, and every key tile's keys dividing one, a tile lies wholly within the band or
    wholly past it."""
    if isinstance(keys, int) and BAND_ALIGN % keys:
        raise ValueError(f"a key tile of {keys} keys straddles a band's origins, whole {BAND_ALIGN}s: a tile "
                         "of a band divides them")
    column = jnp.asarray(k_first, jnp.int32) - origin
    inside = (column >= 0) & (column <= width - keys)
    return jnp.clip(column, 0, width - keys), inside
