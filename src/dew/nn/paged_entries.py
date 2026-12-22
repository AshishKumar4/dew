"""A paged cache's pool read through its rows' page tables: the pool and its tables in their groups
(`grouped`, `whole_pool_table`), its pages laid as rows (`gather_pages`), and a slot leaf's entries where they
lie (`PagedEntries`), which a kernel reads without gathering them; and whether each device of a mesh reads its
own group's part (`shards_are_groups`)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from flax import struct

from dew.mesh import mesh_axes


def grouped(array: jax.Array, axis: int, groups: int) -> jax.Array:
    """`array` with `axis` split in two, `[groups, size // groups]`, the group outer."""
    return array.reshape(*array.shape[:axis], groups, array.shape[axis] // groups, *array.shape[axis + 1:])


def shards_are_groups(groups: int, rows) -> bool:
    """Whether the shards of rows a mesh lays on `rows`, a spec's entry, are a pool's `groups`: a kernel run
    a shard then takes its own group's part of the pool, which its rows' tables name pages of. Else each
    shard takes the pool whole, the tables indexing all of it (`whole_pool_table`)."""
    mesh = jax.sharding.get_abstract_mesh()
    return 1 < groups == math.prod(mesh.shape[axis] for axis in mesh_axes(rows))


def entry_at(entries: jax.Array, per: int, size: int) -> tuple[jax.Array, jax.Array]:
    """The page column and in-page offset of each entry (a run of `per` slots) of a paged slot leaf in pages
    of `size` slots: its owning slot's, the run's last (`SlotLeaf`)."""
    owning = entries * per + per - 1
    return owning // size, (owning % size) // per


def whole_pool_table(table: jax.Array, pages: int, groups: int) -> jax.Array:
    """A grouped pool's `table` `[rows, pages a row]` indexing its `pages` whole: each group's rows' pages
    past the start of the group's part (`grouped`); an ungrouped pool's as it is."""
    if groups == 1:
        return table
    rows = table.shape[0]
    starts = jnp.arange(rows, dtype=table.dtype) // (rows // groups) * (pages // groups)
    return table + starts[:, None]


def gather_pages(pool: jax.Array, table: jax.Array, groups: int) -> jax.Array:
    """The existing grouped page read as `[rows, capacity, heads, ...]`."""
    rows = jax.vmap(lambda part, index: part[:, index], in_axes=(1, 0), out_axes=1)(
        grouped(pool, 1, groups), grouped(table, 0, groups))
    return jnp.moveaxis(rows.reshape(pool.shape[0], table.shape[0],
                                     table.shape[1] * pool.shape[2], *pool.shape[3:]), 0, 2)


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

    def at(self, entries: jax.Array) -> jax.Array:
        """Each row's `entries` `[rows, K]` alone, `[rows, K, *shape]`."""
        page, offset = self.places(entries)
        held = self.ungrouped()
        return held.pool[jnp.take_along_axis(held.table, page, axis=1), offset]

    def gathered(self) -> jax.Array:
        """Every entry of each row in order, `[rows, count, *shape]`."""
        if self.size % self.per == 0:
            return gather_pages(self.pool[None], self.ungrouped().table, 1)[:, :, 0]
        # Entries of runs a page boundary splits lie in their closing slots' pages, not in entry order.
        return self.at(jnp.broadcast_to(jnp.arange(self.count, dtype=jnp.int32),
                                        (self.table.shape[0], self.count)))
