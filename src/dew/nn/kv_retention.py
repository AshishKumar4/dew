"""How a looped decoder's cached call keeps each row's cache as the pass it exits at left it: a row's own
entries by its rows, and a paged store's pool at the slots its tokens' writes took, a slot leaf's at the
entries its tokens closed (`kept_rows`), each placed as the write placed it (`kv_cache.paged_places`,
`kv_cache.in_groups`)."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.host_memory import fetched_at, on_host, stored_at
from dew.nn.kv_cache import (
    CURSOR,
    POOLED,
    SLOT_LEAVES,
    TABLE,
    AdmittedRows,
    CacheSpec,
    Opened,
    appended_slots,
    grouped,
    in_groups,
    leaf_name,
    mixed_positions,
    on_device,
    paged_places,
    row_axis,
)
from dew.nn.scatter import DROPPED

if TYPE_CHECKING:
    from dew.nn.inputs import Admitted


class CallTokens(NamedTuple):
    """A cached call's tokens as its writes place them (`written_slots`): their `shape` `[B, S]`, which are
    real (`valid`, every one where None), a serving step's mixed call's admission (`admitted`,
    `dew.nn.inputs.Admitted`, its tokens `[1, rows + A * W]`), and its paged pool's groups
    (`KVCache.groups`)."""

    shape: tuple[int, int]
    valid: jax.Array | None = None
    admitted: Admitted | None = None
    groups: int = 1


def written_slots(index: jax.Array, call: CallTokens) -> tuple[jax.Array, jax.Array]:
    """Each of `call`'s tokens' row and slot its cache write takes, `[tokens]` each, a slot of -1 where it
    writes none, from its rows' cursors `index` `[rows]` as the call found them: each row's real tokens
    after its cursor (`cache_positions`'s), or a mixed call's, a decoding row's token at its row and an
    admitted piece's at its slot (`mixed_positions`'s)."""
    rows = index.shape[0]
    valid = jnp.ones(call.shape, bool) if call.valid is None else jnp.asarray(call.valid, bool)
    if call.admitted is None:
        owners = jnp.broadcast_to(jnp.arange(rows)[:, None], call.shape)
        return owners.reshape(-1), appended_slots(index, valid).reshape(-1)
    owners = AdmittedRows.of(call.admitted, rows, call.shape[1]).token_rows()
    return owners, mixed_positions(index, call.admitted, valid)[0]


def kept_rows(held: Mapping, latest: Mapping, exited: jax.Array, entering: Mapping | None = None,
              call: CallTokens | None = None, stated: Callable[[], CacheSpec] | None = None) -> dict:
    """`latest`, a decode cache's entries by name, with each `exited` row's (`[B]`) as `held` holds them: a
    leaf by its rows (`row_axis`), a paged store's pool (`POOLED`), which holds no row, at the slots the
    call's tokens of those rows took (`written_slots`: from the store's cursors as the call found them,
    `entering`, and its tokens, `call`) through the pages their rows' tables name, a slot leaf's at the
    entries those tokens wrote, its writes' footprint as the cache's holders state it (`stated`, the cache's
    `CacheSpec`, read for a slot leaf alone: `Opened.per`): an entry of a run of slots where its run's last
    slot's token wrote it (`kv_cache.paged_places`); a leaf `held` holds as `latest` does as it is. A pool
    whose call states neither is refused, as is a slot leaf whose footprint none states (row 17480: a pool
    of pages kept no row's own, so a count over a cache its passes share, or an exit, was refused over one;
    its review: a window's entry was restored at a slot's place)."""
    leaves, structure = jax.tree_util.tree_flatten_with_path(dict(latest))
    named = dict(leaves)
    # Read once, where a slot leaf asks it.
    stated = None if stated is None else functools.cache(stated)
    found = {} if entering is None else dict(jax.tree_util.tree_leaves_with_path(dict(entering)))
    stores = {path[:-1] for path in named if leaf_name(path) == TABLE}
    kept = []
    for (path, last), old in zip(leaves, structure.flatten_up_to(dict(held)), strict=True):
        if last is old:
            kept.append(last)
        elif path[:-1] in stores and leaf_name(path) in POOLED:
            cursor = found.get((*path[:-1], jax.tree_util.DictKey(CURSOR)))
            if cursor is None or call is None:
                raise ValueError("a cached call keeping each row's own last pass's cache (an early exit's, a "
                                 "count's over a cache its passes share) keeps a pool of pages at the slots "
                                 "its tokens took, which this call states none of")
            table = named[(*path[:-1], jax.tree_util.DictKey(TABLE))]
            banked = bool(row_axis(path))
            # The pool's pages' slots, its keys' (a slot leaf's entries are fewer a page, `SlotLeaf`).
            size = named[(*path[:-1], jax.tree_util.DictKey("cached_key"))].shape[3 if banked else 2]
            per = _run(stated, path) if leaf_name(path) in SLOT_LEAVES else 1
            kept.append(_slots_kept(last, old, table, cursor, exited, call, banked=banked, size=size,
                                    per=per))
        else:
            kept.append(_row_kept(last, old, exited, row_axis(path)))
    return jax.tree_util.tree_unflatten(structure, kept)


def _run(stated: Callable[[], CacheSpec] | None, path: tuple) -> int:
    """The run of slots an entry of the slot leaf at `path` holds, as the cache's holders state it
    (`stated`, `Opened.per`); refused where none states it."""
    if stated is None:
        raise ValueError(f"a cached call keeping each row's own last pass's cache keeps its slot leaf "
                         f"{leaf_name(path)!r} at the entries its tokens wrote, whose footprint (a run of "
                         f"slots an entry) the cache's holders state, and this call states none")
    spec = stated()
    for key in path:
        if not (isinstance(spec, Mapping) and isinstance(key, jax.tree_util.DictKey)):
            spec = None
            break
        spec = spec.get(key.key)
    if not isinstance(spec, Opened):
        raise ValueError(f"the cache's holders state no slot leaf at {jax.tree_util.keystr(path)}")
    return spec.per


def _row_kept(last: jax.Array, held: jax.Array, exited: jax.Array, axis: int) -> jax.Array:
    """`last` with each `exited` row's (on `axis`, after its layers under a run's bank) as `held` holds it
    (`kept_rows`); a leaf of no rows as it is."""
    batch = exited.shape[0]
    if last.ndim <= axis:
        return last
    if last.shape[axis] != batch:
        raise ValueError("a cached call keeping each row's own last pass's cache (an early exit's, a count's "
                         f"over a cache its passes share) keeps it by its rows, and an entry of shape "
                         f"{last.shape} holds no row of its {batch}")
    return jnp.where(exited.reshape(*(1,) * axis, batch, *(1,) * (last.ndim - axis - 1)), held, last)


def _slots_kept(last: jax.Array, held: jax.Array, table: jax.Array, index: jax.Array, exited: jax.Array,
                call: CallTokens, *, banked: bool, size: int, per: int) -> jax.Array:
    """The pool leaf `last` `[heads, pages, entries a page, ...]` (its layers first under a run's bank) with
    each of `call`'s tokens of an `exited` row at its entry as `held` holds it (`kept_rows`): its slot
    after its row's cursor `index` (`written_slots`), placed as its write placed it (`paged_places`,
    `in_groups`) in pages of `size` slots; a slot leaf's of runs of `per` slots (`Opened.per`) where a
    token's slot closes its run, its entry's place, every other token restoring none. An offloaded pool's
    (`KVCache.offloaded`) a token's entry at a time where it lies, so no page crosses to the device
    (`_host_slots_kept`)."""
    axis = 2 if banked else 1

    def places(table: jax.Array, index: jax.Array) -> tuple[jax.Array, jax.Array]:
        rows, positions = written_slots(index, call)
        exiting = exited[jnp.minimum(rows, exited.shape[0] - 1)] & ((positions + 1) % per == 0)
        return paged_places(table, rows, jnp.where(exiting, positions, -1), size, per=per)

    def restored(last: jax.Array, held: jax.Array, page: jax.Array, offset: jax.Array) -> jax.Array:
        at = (slice(None), page, offset)
        return last.at[at].set(held.at[at].get(mode="clip"), mode="drop")

    if on_host(last):
        page, offset = jax.vmap(places)(table, index) if banked else places(table, index)
        return _host_slots_kept(last, held, page, offset, call.groups, axis)

    def kept(last: jax.Array, held: jax.Array, table: jax.Array, index: jax.Array) -> jax.Array:
        return in_groups(restored, (last, held), places(table, index), call.groups, 1)
    return on_device(kept, last, held, table, index, banked=banked)


def _host_slots_kept(last: jax.Array, held: jax.Array, page: jax.Array, offset: jax.Array, groups: int,
                     axis: int) -> jax.Array:
    """`_slots_kept` of an offloaded pool `last` (its pages on `axis`, after its layers under a run's bank):
    each token's entry (`page` in its group's part, `offset`, `[tokens]`, a layer's `[layers, tokens]`) copied
    from `held` to `last` where they lie, the slot alone (`fetched_at`, `stored_at` at its layer, page and
    offset), no page read to the device and none written back; a token restoring none (its page
    `DROPPED`) writes nothing (`stored_at`'s `kept`), a loop's one form of a host write a count decides
    (`_banked_page_copies`)."""
    part, last_page = last.shape[axis] // groups, last.shape[axis] - 1
    starts = jnp.arange(groups, dtype=page.dtype)[:, None] * part
    page = jnp.where(page == DROPPED, DROPPED, (grouped(page, page.ndim - 1, groups) + starts).reshape(
        page.shape))
    banked = axis == 2
    axes = (0, 2, 3) if banked else (1, 2)

    def layer_kept(layer: jax.Array, pool: jax.Array) -> jax.Array:
        pages, offsets = (page[layer], offset[layer]) if banked else (page, offset)

        def token(index: jax.Array, pool: jax.Array) -> jax.Array:
            slot = (jnp.minimum(pages[index], last_page), offsets[index])
            at = (layer, *slot) if banked else slot
            return stored_at(pool, fetched_at(held, at, axes), at, axes, kept=pages[index] <= last_page)

        return jax.lax.fori_loop(0, pages.shape[0], token, pool)

    return jax.lax.fori_loop(0, page.shape[0] if banked else 1, layer_kept, last)
