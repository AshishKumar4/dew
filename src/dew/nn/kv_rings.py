"""A decode cache's rings, and a loop's later pass's cache beside its first pass's store.

A ring keeps each row's last places of a store, each written at its place modulo the ring's size, each slot's
place read off the row's cursor (`ring_places`): a block drafter's local context (`block_draft.ContextStore`)
and a loop's later pass's own keys of its window (`Loop.pass_kv_window`, `ring_spec`, `ring_written`). That
pass reads them beside its first pass's whole store of its layer, which its view shows it where it lies
(`FIRST_PASS`, `with_first`, `decoder_stack.PassView`) and it reads alone (`Reading`)."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew import _cache
from dew._records import scoped
from dew._rime import composites
from dew.nn import means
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
    write_cache,
    written_as,
)
from dew.nn.precision import at_least_fp32

if TYPE_CHECKING:
    from dew.nn.mixers.pass_keys import OwnWindow

RING = ("ring_key", "ring_value")
"""A loop's later pass's own keys and values of its window, each row's last places in a ring (`ring_spec`),
read beside its first pass's whole store (`FIRST_PASS`)."""
FIRST_PASS = "first_pass"
"""Where a loop's later pass reads its first pass's store of its layer: that store, as the first pass keeps
it, shown in the later pass's own cache under this name (`with_first`), read and never written there."""

_LATER: contextvars.ContextVar[bool] = _cache.outside_launch(
    contextvars.ContextVar("dew_later_pass", default=False))


def later_pass() -> contextlib.AbstractContextManager[None]:
    """Within the block, the calls are a loop's later pass's (`looping._Passes.stepped`), whose attention
    reads its first pass's keys beside its own of its window over a cache (`in_later_pass`)."""
    return scoped(_LATER, value=True)


def in_later_pass() -> bool:
    """Whether the calls are a loop's later pass's (`later_pass`): the role a layer's cache takes there, as
    it first opens it (`later_cache_of`) and as it reads it after."""
    return _LATER.get()


class LaterPublished(NamedTuple):
    """A provider's publication in a loop's later pass (`publish_later`): its ordinary `entry`, the store
    its own keys of its later pass make, which the layers after its block read; beside it what its block's
    layers sharing its keys alone read: its first pass's store (`first`) and its own keys of its window
    (`window`, `pass_keys.OwnWindow`), each empty until published. The pass leaves its `entry` alone
    (`block_left`), so what the block leaves is every pass's alike."""

    entry: tuple = ()
    first: tuple = ()
    window: OwnWindow | None = None


def publish_later(kv_store: dict, name: str | None, **parts) -> None:
    """`parts` of the later pass's publication under `name` (`LaterPublished`), beside any it holds."""
    held = kv_store.get(name)
    kv_store[name] = (held if isinstance(held, LaterPublished) else LaterPublished())._replace(**parts)


def block_left(kv_store: dict | None) -> dict | None:
    """`kv_store` as a pass leaves its block: each later pass's publication its ordinary entry alone
    (`LaterPublished`)."""
    if kv_store is None:
        return None
    return {name: held.entry if isinstance(held, LaterPublished) else held for name, held in kv_store.items()}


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
    held. The ring keeps each place at its place modulo its size, the call's last `size` places alone, a
    held row's (`kv_cache.holding`) none; under a staged call (`kv_cache.staged`) it is kept after each
    token, the ring before it with that token written, so a commit keeps any prefix of the call."""
    held = cache_variables(module, {name: spec[name] for name in RING})
    size = held[RING[0]].value.shape[1]
    count = module.get_variable("cache", CURSOR)
    before = count - jnp.sum(positions >= 0, axis=1, dtype=jnp.int32)
    rows = held_rows()
    written = positions if rows is None else jnp.where(rows[:, None], -1, positions)
    slots = jnp.where(written >= 0, jnp.mod(written, size), -1)
    # Of a call longer than the ring its last places alone, one write a slot.
    last = jnp.where(written >= count[:, None] - size, slots, -1)
    entered = {name: held[name].value for name in RING}
    for name, incoming in zip(RING, (key, value), strict=True):
        written_as(name, entered[name].dtype, incoming.dtype)
        if is_staged():
            def step(ring, token):
                slot, each = token
                ring = write_cache(ring, each[:, None], slot[:, None])
                return ring, ring

            rings = jax.lax.scan(step, entered[name], (slots.T, jnp.moveaxis(incoming, 1, 0)))[1]
            kept(held[name], rings, name)
        else:
            kept(held[name], write_cache(entered[name], incoming, last), name)
    keys, values = (jnp.concatenate([entered[name], incoming], axis=1)
                    for name, incoming in zip(RING, (key, value), strict=True))
    return keys, values, jnp.concatenate([ring_places(before, size), positions], axis=1)


@dataclasses.dataclass(frozen=True)
class Reading(Append):
    """A loop's later pass's read of its first pass's store at its layer (`FIRST_PASS`): what that pass
    wrote this call, read as that pass reads it, none of it written again; published beside its own
    (`LaterPublished.first`). A layer whose keys others share keeps its own whole beside it (`own`), the
    store the layers after its block read as its last pass left it."""

    own: Append | None = None

    def __call__(self, key: jax.Array, value: jax.Array, *, cut: bool = False
                 ) -> tuple[jax.Array, jax.Array]:
        return self.store.read(cut=cut)

    def published(self, kv_store: dict, name: str, entry: tuple) -> None:
        """The first pass's read as `first`, and the pass's own store whole (`own`, its keys written,
        `pass_keys.ringed`) as its `entry`, of `name`'s later publication (`publish_later`): its tokens'
        slots, places and history the first pass's, of the same tokens."""
        own = None if self.own is None else (*self.own.store.read(), *entry[2:])
        publish_later(kv_store, name, entry=own, first=entry)

    def places(self, places: jax.Array) -> jax.Array:
        if self.own is not None:
            self.own.places(places)
        return self.store.read_places()

    def documents(self, segments: jax.Array | None) -> jax.Array:
        if self.own is not None:
            self.own.documents(segments)
        if not self.store.layout.documents:
            return cached_validity(self.store.module, self.store.keys_read).astype(jnp.int32)
        return self.store.read_slots(DOCUMENTS)

    def groups(self, name: str, groups: jax.Array | None) -> jax.Array:
        if self.own is not None:
            self.own.groups(name, groups)
        return self.store.read_groups(name)


def with_first(own: Mapping, first: Mapping) -> tuple[Mapping, tuple[tuple[str, ...], ...]]:
    """A later pass's cache entry `own` of a layer, its first pass's entry `first` of the layer beside it:
    each store of `first` (a module's cache holding keys) under `FIRST_PASS` in `own`'s module at the same
    path, which reads it there (`decoder_stack.PassView`); and those paths, which `without_first` takes back
    out alone."""
    if "cached_key" in first:
        return {**own, FIRST_PASS: dict(first)}, ((),)
    shown, paths = dict(own), []
    for name, entry in first.items():
        if isinstance(entry, Mapping):
            nested, held = with_first(own.get(name, {}), entry)
            if held:
                shown[name] = nested
                paths += [(name, *path) for path in held]
    return (shown, tuple(paths)) if paths else (own, ())


def without_first(entry: Mapping, paths: tuple[tuple[str, ...], ...]) -> Mapping:
    """A later pass's cache entry without the first pass's stores `with_first` showed it at `paths`, a
    module it made for them alone dropped where the pass wrote nothing of its own there."""
    if not paths:
        return entry
    kept = {name: held for name, held in entry.items() if not (name == FIRST_PASS and () in paths)}
    for name in {path[0] for path in paths if path}:
        nested = without_first(kept[name], tuple(path[1:] for path in paths if path and path[0] == name))
        if nested:
            kept[name] = nested
        else:
            del kept[name]
    return kept


@runtime_checkable
class HoldsLaterCache(Protocol):
    """A module whose decode cache in a loop's later pass is other than its first pass's (`later_cache_of`):
    a ring of its own keys of its window beside its first pass's store (`RING`)."""

    def later_cache_spec(self, rows: int) -> CacheSpec: ...


def later_cache_of(module: nn.Module, rows: int) -> CacheSpec:
    """`module`'s decode cache for `rows` rows in a loop's later pass (`HoldsLaterCache`), else its own
    (`kv_cache.cache_of`)."""
    return module.later_cache_spec(rows) if isinstance(module, HoldsLaterCache) else cache_of(module, rows)


def carried_attention(query, keys, values, lengths, starts, sinks, carried: composites.Carried, *,
                      softcap=None) -> jax.Array:
    """One query a row `[rows, heads, head_dim]` over its first `lengths` keys of `keys` and `values` `[rows,
    capacity, kv_heads, ...]` from its `starts` where given, beside the layer's `sinks` `[heads]` where it
    has them, from a `carried` state (`composites.Carried`: the softmax's before the first key, `[rows,
    heads, 1]` natural statistics, `[rows, 1, heads, Dv]` values): the meaning Rime's decode computes from
    that state (`kv_cache.rime_paged`), the keys' finished state, the sinks' and the carried one merged as
    a split's merge joins them (`means.merged_state`)."""
    heads, width = query.shape[1:]
    groups, wide = heads // keys.shape[2], at_least_fp32(query.dtype, carried.m.dtype)
    logits = jnp.einsum("rhd,rkhd->rhk", query.astype(wide),
                        jnp.repeat(keys, groups, axis=2).astype(wide)) * jnp.asarray(width ** -0.5, wide)
    if softcap is not None:
        logits = softcap * jnp.tanh(logits / softcap)
    index = jnp.arange(keys.shape[1])[None]
    seen = (index < lengths[:, None]) & (True if starts is None else index >= starts[:, None])
    logits = jnp.where(seen[:, None], logits, -jnp.inf)
    anchor = jnp.max(logits, axis=-1)
    weights = jnp.exp(logits - jnp.where(jnp.isfinite(anchor), anchor, 0.0)[..., None])
    total = jnp.sum(weights, axis=-1)
    own = means.finished(
        jnp.einsum("rhk,rkhd->rhd", weights, jnp.repeat(values, groups, axis=2).astype(wide)), total)
    # A state of no values (`acc` None) carries weight alone, as Rime's decode reads it.
    earlier = (jnp.zeros_like(own) if carried.acc is None
               else means.finished(carried.acc[:, 0].astype(wide), carried.total[..., 0]))
    states = [(own, total, anchor), (earlier, carried.total[..., 0], carried.m[..., 0])]
    if sinks is not None:
        # A sink one more key of no value (`attention_sinks`).
        sunk = jnp.broadcast_to(sinks.astype(wide), anchor.shape)
        states.append((jnp.zeros_like(own), jnp.ones_like(anchor), sunk))
    outputs, totals, anchors = (jnp.stack(each, axis=2) for each in zip(*states, strict=True))
    return means.merged_state(outputs, totals.astype(wide), anchors.astype(wide), means.Units(),
                              axis=2)[0].astype(query.dtype)
