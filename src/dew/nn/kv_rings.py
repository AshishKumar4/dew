"""A decode cache's rings, and a loop's later pass's cache beside its first pass's store.

A ring keeps each row's last places of a store, each written at its place modulo the ring's size, each slot's
place read off the row's cursor (`ring_places`): a block drafter's local context (`block_draft.ContextStore`)
and a loop's later pass's own keys of its window (`Loop.pass_kv_window`, `ring_spec`, `ring_written`). That
pass reads them beside its first pass's whole store of its layer, which its view shows it where it lies
(`FIRST_PASS`, `with_first`, `decoder_stack.PassView`) and it reads alone (`Reading`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.nn.kv_cache import (
    CURSOR,
    DOCUMENTS,
    Append,
    CacheSpec,
    Opened,
    cache_of,
    cache_variables,
    cached_validity,
    cursor,
    held_rows,
    is_staged,
    kept,
)

RING = ("ring_key", "ring_value")
"""A loop's later pass's own keys and values of its window, each row's last places in a ring (`ring_spec`),
read beside its first pass's whole store (`FIRST_PASS`)."""
FIRST_PASS = "first_pass"
"""Where a loop's later pass reads its first pass's store of its layer: that store, as the first pass keeps
it, shown in the later pass's own cache under this name (`with_first`), read and never written there."""


def ring_places(count: jax.Array, size: int) -> jax.Array:
    """Each slot's place in a ring of `size` slots after `count` `[rows]` places were written into it, each
    at its place modulo `size`: the latest place below the count a slot holds, negative where the count
    has reached no place of it, so the slot holds none."""
    slots = jnp.arange(size)[None]
    return count[:, None] - 1 - jnp.mod(count[:, None] - 1 - slots, size)


def ring_spec(rows: int, size: int, kv_heads: int, head_dim: int, value_dim: int, dtype) -> CacheSpec:
    """A loop's later pass's ring of `size` slots a row (`RING`): its keys and values as its layer computes
    them, in no page and no format of its cache's, whose length is the first pass's store's, and its cursor,
    each row's count of places, which places each slot (`ring_places`)."""
    return {RING[0]: Opened((rows, size, kv_heads, head_dim), dtype),
            RING[1]: Opened((rows, size, kv_heads, value_dim), dtype), **cursor(rows)}


def ring_written(module: nn.Module, spec: CacheSpec, key: jax.Array, value: jax.Array,
                 positions: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The keys and values `module`'s ring (`ring_spec`'s `spec`) held as the call entered it, then the
    call's `key` and `value` `[rows, tokens, ...]`, and each one's place `[rows, size + tokens]` (the call's
    `positions`, -1 padding, its cursor advanced past them, `kv_cache.cache_positions`), -1 where none is
    held; the ring left holding each slot's latest place, a held row's (`kv_cache.holding`) as it entered.
    Under a staged call (`kv_cache.staged`) the ring is kept after each token, so a commit keeps any prefix
    of the call."""
    held = cache_variables(module, {name: spec[name] for name in RING})
    size = held[RING[0]].value.shape[1]
    before = module.get_variable("cache", CURSOR) - jnp.sum(positions >= 0, axis=1, dtype=jnp.int32)
    places = jnp.concatenate([ring_places(before, size), positions], axis=1)
    keys, values = (jnp.concatenate([held[name].value, incoming], axis=1)
                    for name, incoming in zip(RING, (key, value), strict=True))
    rows = held_rows()
    written = positions if rows is None else jnp.where(rows[:, None], -1, positions)
    # The latest place each token leaves the ring holding (its own, or the one before it past padding), the
    # call's last alone unless a commit may keep a prefix of it.
    reached = jax.lax.cummax(jnp.maximum(written, before[:, None] - 1), axis=1)
    reached = reached if is_staged() else reached[:, -1:]
    laid = jnp.concatenate([places[:, :size], written], axis=1)
    owns = (laid >= 0)[:, None, None, :] & (laid[:, None, None, :] <= reached[:, :, None, None]) & (
        jnp.mod(laid, size)[:, None, None, :] == jnp.arange(size)[None, None, :, None])
    index = jnp.argmax(jnp.where(owns, laid[:, None, None, :], -1), axis=-1)
    for name, stored in zip(RING, (keys, values), strict=True):
        ring = jnp.moveaxis(jax.vmap(lambda each, at: each[at])(stored, index), 1, 0)
        kept(held[name], ring if is_staged() else ring[0], name)
    return keys, values, places


@dataclasses.dataclass(frozen=True)
class Reading(Append):
    """A loop's later pass's read of its first pass's store at its layer (`FIRST_PASS`): what that pass
    wrote this call, read as that pass reads it, none of it written again."""

    def __call__(self, key: jax.Array, value: jax.Array, *, cut: bool = False
                 ) -> tuple[jax.Array, jax.Array]:
        return self.store.read(cut=cut)

    def places(self, places: jax.Array) -> jax.Array:
        return self.store.read_places()

    def documents(self, segments: jax.Array | None) -> jax.Array:
        if not self.store.layout.documents:
            return cached_validity(self.store.module, self.store.keys_read).astype(jnp.int32)
        return self.store.read_slots(DOCUMENTS)

    def groups(self, name: str, groups: jax.Array | None) -> jax.Array:
        return self.store.read_groups(name)


def with_first(own: Mapping, first: Mapping) -> Mapping:
    """A later pass's cache entry `own` of a layer, its first pass's entry `first` of the layer beside it:
    each store of `first` (a module's cache holding keys) under `FIRST_PASS` in `own`'s module at the same
    path, which reads it there (`decoder_stack.PassView`)."""
    shown = _shown(own, first)
    return own if shown is None else shown


def _shown(own: Mapping, first: Mapping) -> dict | None:
    """`with_first`'s entry, None where `first` holds no store."""
    if "cached_key" in first:
        return {**own, FIRST_PASS: dict(first)}
    nested = {name: shown for name, entry in first.items()
              if isinstance(entry, Mapping) and (shown := _shown(own.get(name, {}), entry)) is not None}
    return {**own, **nested} if nested else None


def without_first(entry):
    """A cache entry without the first pass's stores `with_first` showed in it."""
    if not isinstance(entry, Mapping):
        return entry
    return {name: without_first(held) for name, held in entry.items() if name != FIRST_PASS}


@runtime_checkable
class HoldsLaterCache(Protocol):
    """A module whose decode cache in a loop's later pass is other than its first pass's (`later_cache_of`):
    a ring of its own keys of its window beside its first pass's store (`RING`)."""

    def later_cache_spec(self, rows: int) -> CacheSpec: ...


def later_cache_of(module: nn.Module, rows: int) -> CacheSpec:
    """`module`'s decode cache for `rows` rows in a loop's later pass (`HoldsLaterCache`), else its own
    (`kv_cache.cache_of`)."""
    return module.later_cache_spec(rows) if isinstance(module, HoldsLaterCache) else cache_of(module, rows)
