"""How a looped decoder's cached call keeps each row's cache as the pass it exits at left it: the passes after
a row's last write none of its entries (`kv_cache.holding`), and the rows' own leaves no store writes (a
recurrent state, a cursor) are kept by their rows (`kept_rows`)."""

from __future__ import annotations

from collections.abc import Mapping

import jax
import jax.numpy as jnp

from dew.nn.kv_cache import POOLED, TABLE, leaf_name, row_axis


def kept_rows(held: Mapping, latest: Mapping, exited: jax.Array) -> dict:
    """`latest`, a decode cache's entries by name, with each `exited` row's (`[B]`) as `held` holds them, a
    leaf by its rows (`row_axis`); a paged store's pool (`POOLED`), which holds no row, as `latest` holds
    it: the passes after a row's last wrote none of its entries there (`kv_cache.holding`), and a leaf
    `held` holds as `latest` does as it is (row 17480: a pool of pages kept no row's own, so a count over a
    cache its passes share, or an exit, was refused over one; rows 17667 and 17668: a restore after the
    passes placed a compressed window where its writer placed none, and moved an offloaded pool's every
    entry a token)."""
    leaves, structure = jax.tree_util.tree_flatten_with_path(dict(latest))
    stores = {path[:-1] for path, _ in leaves if leaf_name(path) == TABLE}
    kept = []
    for (path, last), old in zip(leaves, structure.flatten_up_to(dict(held)), strict=True):
        if last is old or (path[:-1] in stores and leaf_name(path) in POOLED):
            kept.append(last)
        else:
            kept.append(_row_kept(last, old, exited, row_axis(path)))
    return jax.tree_util.tree_unflatten(structure, kept)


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
