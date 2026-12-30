"""A paged cache's pool read through its rows' page tables: the pool and its tables in their groups
(`grouped`, `whole_pool_table`), its pages laid as rows (`gather_pages`), a slot leaf's entries where they
lie (`PagedEntries`), which a kernel reads without gathering them, how a mesh lays what a decode's launch a
device reads, its own group's part alone or not (`shard_specs`, `shards_are_groups`), and some of a cache's
rows, each within its group (`GroupedRows`)."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import struct
from jax.sharding import PartitionSpec as P

from dew.mesh import inferred_like, logical_spec, mesh_axes
from dew.nn.scatter import DROPPED, gather_positions


def grouped(array: jax.Array, axis: int, groups: int) -> jax.Array:
    """`array` with `axis` split in two, `[groups, size // groups]`, the group outer."""
    return array.reshape(*array.shape[:axis], groups, array.shape[axis] // groups, *array.shape[axis + 1:])


class GroupedRows(NamedTuple):
    """Some of a cache's rows, in the order a call takes them (`KVStore`'s `rows`): `within` `[R]` each one's
    row in its own group, a group's together, of the `groups` equal groups the cache's rows split into. Each
    is read and written within its group's part, so the group is a batch dimension GSPMD splits wherever the
    rows split; an index over every row gathers the cache onto each device."""

    within: jax.Array
    groups: int = 1

    def apart(self, fn: Callable[..., jax.Array], held: jax.Array, *each: jax.Array, axis: int = 0
              ) -> jax.Array:
        """`fn(part, within, *each)` over each group's part of `held`, its rows on `axis`, and its share of
        these rows and of `each` (their leading axis these rows'), the groups' results joined."""
        if self.groups == 1:
            return fn(held, self.within, *each)
        out = jax.vmap(fn, in_axes=(axis, *(0,) * (1 + len(each))), out_axes=axis)(
            grouped(held, axis, self.groups), *(grouped(x, 0, self.groups) for x in (self.within, *each)))
        return out.reshape(*out.shape[:axis], -1, *out.shape[axis + 2:])

    def of(self, held: jax.Array) -> jax.Array:
        """`held` `[rows, ...]` at these rows, `[R, ...]`; one past its group's reads zeros."""
        return self.apart(functools.partial(jnp.take, axis=0, mode="fill", fill_value=0), held)

    def at(self, held: jax.Array, entries: jax.Array) -> jax.Array:
        """`held` `[rows, entries, ...]` at these rows' `entries` `[R, K]` alone, `[R, K, ...]`."""
        return self.apart(lambda part, within, entries: part[within[:, None], entries], held, entries)


def shard_ways(split) -> int:
    """How many ways the mesh in context splits a dimension laid on `split`, a spec's entry."""
    mesh = jax.sharding.get_abstract_mesh()
    return math.prod(mesh.shape[axis] for axis in mesh_axes(split))


def shards_are_groups(groups: int, rows) -> bool:
    """Whether the shards of rows a mesh lays on `rows`, a spec's entry, are a pool's `groups`: a kernel run
    a shard then takes its own group's part of the pool, which its rows' tables name pages of. Else each
    shard takes the pool whole, the tables indexing all of it (`whole_pool_table`)."""
    return 1 < groups == shard_ways(rows)


DECODE_QUERY = ("activation_batch", "activation_heads", None)
"""The logical axes of a decode query `[rows, heads, head_dim]`."""


def query_shards(shape: tuple[int, ...]) -> tuple[int, int]:
    """How many ways the mesh splits a decode query's rows, and its heads, its `shape` `[rows, heads, D]`."""
    rows, heads = (*logical_spec(DECODE_QUERY, shape), None, None)[:2]
    return shard_ways(rows), shard_ways(heads)


class ShardSpecs(NamedTuple):
    """How a mesh lays what a decode's launch a device takes (`shard_specs`): its `queries` `[rows, heads,
    D]`; a cache's `pools`; its operands a row (lengths, spans, tables) by their `rows`; its sinks a head by
    their `heads`; the pools' `scales`; and whether each device reads its own group's part of a pool alone
    (`split`, `shards_are_groups`)."""

    queries: P
    pools: P
    rows: P
    heads: P
    scales: P
    split: bool


def shard_specs(shape: tuple[int, ...], *, paged: bool, groups: int) -> ShardSpecs:
    """The specs of a decode's launch a device over queries `shape` `[rows, heads, D]`, by its logical axes
    (`DECODE_QUERY`): a pool's its key heads, `[heads, pages, page, D]`, and where the rows' shards are its
    `groups` its pages, its scales alike (`[heads, pages, page]`); a dense cache's, `[rows, capacity, heads,
    D]`, its rows and heads (scales `[rows, heads, capacity]`)."""
    queries = logical_spec(DECODE_QUERY, shape)
    # A spec leaves off trailing whole dimensions.
    rows, heads = (*queries, None, None)[:2]
    split = shards_are_groups(groups, rows)
    pages = P(heads, rows) if split else P(heads)
    return ShardSpecs(queries, pages if paged else P(rows, None, heads), P(rows), P(heads),
                      pages if paged else P(rows, heads), split)


def paged_places(table: jax.Array, rows: jax.Array | GroupedRows, positions: jax.Array, size: int, *,
                 per: int = 1) -> tuple[jax.Array, jax.Array]:
    """Each token's page and its offset in the page of a paged pool of pages `size` slots long, at its row
    `rows` and slot `positions` (alike): the page its row's `table` names, `table[row, slot // size]`, in
    its group's part (`in_groups`), `DROPPED` for a slot at -1, past the row's pages, or a row past the
    table's (its group's), whose write drops; `slot % size`, or for an entry of a run of `per` slots, the
    run's last slot its `positions`, `slot % size // per`. Where every write of a token to a pool goes
    (`KVStore._paged`)."""
    named = rows if isinstance(rows, GroupedRows) else GroupedRows(rows)
    safe = jnp.maximum(positions, 0)
    inside = ((positions >= 0) & (named.within < table.shape[0] // named.groups)
              & (safe // size < table.shape[1]))
    column = jnp.where(inside, safe // size, 0)
    pages = named._replace(within=jnp.where(inside, named.within, 0)).apart(
        lambda part, within, column: part[within, column], table, column)
    return jnp.where(inside, pages, DROPPED), safe % size // per


def in_groups(fn: Callable[..., jax.Array], pools: tuple[jax.Array, ...], tokens: tuple[jax.Array, ...],
              groups: int, axis: int) -> jax.Array:
    """`fn(*parts, *held)` over each of `groups` parts of `pools` (alike, their pages on `axis`), each with
    the tokens its group holds (`tokens`, split evenly along their first axis, `grouped`), the first pool's
    parts it writes joined: a grouped pool's tables index their group's part (`paged_places`), which a mesh
    sharding the pages by row group holds where its rows are."""
    return jax.vmap(fn, in_axes=(axis,) * len(pools) + (0,) * len(tokens), out_axes=axis)(
        *(grouped(pool, axis, groups) for pool in pools),
        *(grouped(held, 0, groups) for held in tokens)).reshape(pools[0].shape)


def entry_at(entries: jax.Array, per: int, size: int) -> tuple[jax.Array, jax.Array]:
    """The page column and in-page offset of each entry (a run of `per` slots) of a paged slot leaf in pages
    of `size` slots: its owning slot's, the run's last (`SlotLeaf`)."""
    owning = entries * per + per - 1
    return owning // size, (owning % size) // per


def whole_pool_table(table: jax.Array, pages: int, groups: int) -> jax.Array:
    """A grouped pool's `table` `[rows, ...]`, its pages by row, indexing its `pages` whole: each group's
    rows' past the start of the group's part (`grouped`), one that names none of the part (a negative
    sentinel, or the part's size and past) past every page; an ungrouped pool's as it is."""
    if groups == 1:
        return table
    # In int32: a narrow table's later groups' pages, and the sentinel past them, lie past its range.
    table = table.astype(jnp.int32)
    rows, part = table.shape[0], pages // groups
    starts = jnp.arange(rows, dtype=jnp.int32) // (rows // groups) * part
    named = (table >= 0) & (table < part)
    return jnp.where(named, table + starts.reshape(-1, *(1,) * (table.ndim - 1)), pages)


def gather_slots(pool: jax.Array, pages: jax.Array, offsets: jax.Array) -> jax.Array:
    """Read each row's slots from a head-major pool, keeping the requested
    slots' placement and the pool's head partition."""
    take = inferred_like(lambda head, page, offset: head[page, offset], pages)
    return jax.vmap(take, in_axes=(0, None, None), out_axes=2)(pool, pages, offsets)


def gather_pages(pool: jax.Array, table: jax.Array, groups: int) -> jax.Array:
    """The existing grouped page read as `[rows, capacity, heads, ...]`."""
    rows = jax.vmap(lambda part, index: part[:, index], in_axes=(1, 0), out_axes=1)(
        grouped(pool, 1, groups), grouped(table, 0, groups))
    return jnp.moveaxis(rows.reshape(pool.shape[0], table.shape[0],
                                     table.shape[1] * pool.shape[2], *pool.shape[3:]), 0, 2)


def window_slice(offset: jax.Array | int, count: int, total: int, rows: int,
                 live: jax.Array | None = None) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Slice geometry `(entries, in_bounds, safe)` over `[offset, offset + count)` bounded by `[0, total)` and
    optional per-row `live` `[rows]`: `entries` `[1, count]`, or `[rows, count]` where each row's slice starts
    at its own `offset` `[rows]`; `in_bounds` and `safe` `[rows, count]`. An entry before the first (a slice
    starting at a negative offset) is in no bound, as one past the last."""
    entries = jnp.reshape(jnp.asarray(offset, jnp.int32), (-1, 1)) + jnp.arange(count, dtype=jnp.int32)
    in_bounds = jnp.broadcast_to((entries >= 0) & (entries < total), (rows, count))
    if live is not None:
        in_bounds = in_bounds & (entries < live[:, None])
    return entries, in_bounds, jnp.where(in_bounds, entries, 0)


def _held(values: jax.Array, held: jax.Array) -> jax.Array:
    """`values` `[rows, K, *shape]` where `held` `[rows, K]`, zero elsewhere."""
    spread = held.reshape(*held.shape, *((1,) * (values.ndim - 2)))
    return jnp.where(spread, values, jnp.zeros((), values.dtype))


class PagedEntries(struct.PyTreeNode):
    """A paged slot leaf's entries where they lie (`KVStore.paged_entries`): its pool `[pages, entries a page,
    *shape]` and each row's `table` `[rows, pages a row]`, which names its pages within its group's part of
    the pool (`grouped`), an entry the run of `per` slots its closing slot's page of `size` slots holds."""

    pool: jax.Array
    table: jax.Array
    per: int = struct.field(pytree_node=False)
    size: int = struct.field(pytree_node=False)
    groups: int = struct.field(pytree_node=False, default=1)

    @property
    def count(self) -> int:
        """The entries a row's pages hold."""
        return self.table.shape[1] * self.size // self.per

    def places(self, entries: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Each entry's column of its row's table and its offset in that page (`entry_at`)."""
        return entry_at(entries, self.per, self.size)

    def ungrouped(self) -> PagedEntries:
        """The same entries, each row's table naming its pages in the whole pool."""
        return self.replace(table=whole_pool_table(self.table, self.pool.shape[0], self.groups), groups=1)

    def _read(self, entries: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Each row's `entries` `[rows, K]` as their pages hold them, `[rows, K, *shape]`, and whether each
        lies in a page of the pool, `[rows, K]`: one whose table names no page of it (a negative sentinel, or
        one past its pages) holds none, read from its first page in its place. The one read of entries the
        public readers mask by it (`at`, `gathered`, `slice_at`, `slice_owned`)."""
        page, offset = self.places(entries)
        held = self.ungrouped()
        pages = gather_positions(held.table, page, like=page)
        present = (pages >= 0) & (pages < held.pool.shape[0])
        return gather_slots(held.pool[None], jnp.where(present, pages, 0), offset)[:, :, 0], present

    def at(self, entries: jax.Array) -> jax.Array:
        """Each row's `entries` `[rows, K]` alone, `[rows, K, *shape]`: zero where its table names no page of
        the pool (`_read`)."""
        return _held(*self._read(entries))

    def _slice_entries(self, offset: jax.Array | int, count: int,
                       live: jax.Array | None = None) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Gather `[offset, offset + count)` bounded by `[0, self.count)`, optional `live` `[rows]` and the
        pages the rows' tables name (`_read`)."""
        entries, in_bounds, safe = window_slice(offset, count, self.count, self.table.shape[0], live)
        taken, present = self._read(safe)
        return entries, in_bounds & present, taken

    def slice_at(self, offset: jax.Array | int, count: int,
                 live: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
        """Chunk `[offset, offset + count)` of each row's entries (`[rows, count, *shape]`), zeroing entries
        outside `[0, self.count)` (and past `live[row]` when given) without gathering full table width, and
        which of them each row holds (`[rows, count]`)."""
        rows = self.table.shape[0]
        if self.count == 0 or count == 0:
            return (jnp.zeros((rows, count, *self.pool.shape[2:]), self.pool.dtype),
                    jnp.zeros((rows, count), jnp.bool_))
        _, in_bounds, taken = self._slice_entries(offset, count, live)
        return _held(taken, in_bounds), in_bounds

    def slice_owned(self, offset: jax.Array | int, count: int, live: jax.Array) -> jax.Array:
        """Chunk `[offset, offset + count)` of paged `INDEX_FIRSTS` (`[rows, count]`), masking out-of-range
        entries past `min(self.count, live[row])` and recycled-page entries failing ownership
        (`first // per != global_entry`) to `-1` without gathering full table width."""
        rows = self.table.shape[0]
        if self.count == 0 or count == 0:
            return jnp.full((rows, count), -1, self.pool.dtype)
        entries, in_bounds, taken = self._slice_entries(offset, count, live)
        own = in_bounds & (taken // self.per == entries)
        return jnp.where(own, taken, jnp.asarray(-1, taken.dtype))

    def gathered(self) -> jax.Array:
        """Every entry of each row in order, `[rows, count, *shape]`."""
        if self.size % self.per == 0:
            # Each page's entries in order, those of a page the table names none of zero (`_read`'s rule).
            table = self.ungrouped().table
            present = (table >= 0) & (table < self.pool.shape[0])
            pages = gather_pages(self.pool[None], jnp.where(present, table, 0), 1)[:, :, 0]
            return _held(pages, jnp.repeat(present, self.pool.shape[1], axis=1))
        # Entries of runs a page boundary splits lie in their closing slots' pages, not in entry order.
        return self.at(jnp.broadcast_to(jnp.arange(self.count, dtype=jnp.int32),
                                        (self.table.shape[0], self.count)))
