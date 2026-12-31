"""Which keys an attention call's queries see where the call states it: its pairwise mask, key runs or forks
over the layer's own causality (`call_visibility`), their cached places (`fork_key_places`, `fork_anchor`),
its keys' validity (`keys_valid`), the bidirectional groups a causal layer reads (`group_fields`) and the
dense mask they make together (`dense_visibility`), read alike by `CausalSelfAttention` and
`MultiHeadLatentAttention`."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.attention_masks import chunk_mask, visibility_mask
from dew.nn.inputs import AttentionMetadata, fork_runs, fork_slots, intersected_runs
from dew.nn.kv_cache import within_reach
from dew.nn.visibility import windowed


def keys_valid(metadata: AttentionMetadata | None, batch: int, keys: int, *, cached: bool = False
               ) -> jax.Array | None:
    """Validate and return `metadata.key_valid` as boolean `[B, keys]`, or None; a `cached` call's over its
    cache's slots, those of its `keys` it reaches (`kv_cache.within_reach`)."""
    if metadata is None or metadata.key_valid is None:
        return None
    valid = jnp.asarray(within_reach(metadata.key_valid, keys) if cached else metadata.key_valid)
    if valid.shape != (batch, keys) or valid.dtype != jnp.bool_:
        raise ValueError("attention_key_valid must be boolean [B, keys]")
    return valid


def group_fields(causal: bool, *, images: bool, blocks: bool) -> tuple[str, ...]:
    """`AttentionMetadata` bidirectional group field names read by a causal layer."""
    return tuple(name for name, reads in (("image_groups", images), ("block_groups", blocks))
                 if reads and causal)


class CallVisibility(NamedTuple):
    """Explicit per-call visibility (pairwise mask, key runs, or forks) overriding default causality."""

    mask: jax.Array | None
    runs: jax.Array | None
    window: int | None
    key_places: jax.Array
    query_places: jax.Array | None = None
    valid: jax.Array | None = None


def call_visibility(metadata: AttentionMetadata, rotary_positions, *, batch: int, queries: int, keys: int,
                    key_places, sliding_window: int | None, cached: bool = False,
                    anchor: tuple[jax.Array, jax.Array] | None = None,
                    groups: tuple[str, ...] = ()) -> CallVisibility | None:
    """Resolve call-level pairwise mask, key runs, or fork runs (intersected with sliding window)."""
    forked = fork_runs(metadata, batch, queries, anchor if cached else None, groups)
    if metadata.pairwise_mask is None and metadata.key_runs is None and forked is None:
        # A validity alone hides its keys from the layer's own visibility (`_masking`), no call's.
        return None
    key_positions, pairwise = metadata.key_positions, metadata.pairwise_mask
    if cached:
        # A caller states them over its cache's slots, of which the call may read its rows' first alone.
        key_positions, pairwise = jax.tree.map(lambda held: within_reach(held, keys),
                                               (key_positions, pairwise))
    valid = keys_valid(metadata, batch, keys, cached=cached)
    if key_positions is not None and key_positions.shape != (batch, keys):
        raise ValueError("attention_key_positions must be [B, keys]")
    if forked is not None and cached and sliding_window is not None and key_positions is None:
        # A windowed layer reads its cached keys at their places, which forks derive (`fork_key_places`).
        assert anchor is not None, "a cached call over forks follows its row's cache"
        key_positions = fork_key_places(metadata, rotary_positions, anchor[0], batch, queries, keys)
    # A cached call's queries are not its keys: they are read at their rotary positions.
    query_places = jnp.broadcast_to(jnp.asarray(rotary_positions), (batch, queries)) if cached else None
    runs = None
    if metadata.key_runs is not None:
        runs = jnp.asarray(metadata.key_runs)
        if runs.ndim != 4 or runs.shape[:2] != (batch, queries) or runs.shape[-1] != 2:
            raise ValueError("attention_key_runs must be [B, queries, R, 2]")
    if forked is not None:
        runs = forked if runs is None else intersected_runs(forked, runs)
        if not cached and metadata.valid is not None:
            # An uncached call's keys are its tokens: its forks read its real ones alone.
            real = jnp.asarray(metadata.valid, bool)
            valid = real if valid is None else real & jnp.asarray(valid, bool)
    if pairwise is not None:
        pairwise = jnp.asarray(pairwise)
        if pairwise.shape != (batch, queries, keys) or pairwise.dtype != jnp.bool_:
            raise ValueError("attention_pairwise_mask must be boolean [B, queries, keys]")
        # The caller's visibility, its key validity beside it: a later pass counts its window over what the
        # query's ancestry reaches before the validity hides a key (`pass_keys.windowed`), as over runs.
        mask = pairwise[:, None]
        if forked is not None:
            mask = mask & visibility_mask(queries, keys, causal=False, sliding_window=None, key_runs=runs)
        if sliding_window is not None and (key_positions is not None or (forked is not None and not cached)):
            query_positions = jnp.broadcast_to(jnp.asarray(rotary_positions), (batch, queries))
            places = jnp.broadcast_to(jnp.asarray(key_places if key_positions is None else key_positions),
                                      (batch, keys))
            mask = mask & windowed(query_positions[:, :, None], places[:, None, :], sliding_window,
                                   causal=False)[:, None]
        return CallVisibility(mask, None, None, key_places if key_positions is None else key_positions,
                              query_places, valid)
    window = sliding_window if key_positions is not None or (forked is not None and not cached) else None
    key_places = key_places if key_positions is None else key_positions
    return CallVisibility(None, runs, window, key_places, query_places, valid)


def fork_key_places(metadata: AttentionMetadata, rotary_positions, first: jax.Array, batch: int,
                    queries: int, keys: int) -> jax.Array:
    """Per-cache-slot positions `[B, keys]` for a windowed cached call over forks."""
    positions = jnp.broadcast_to(jnp.asarray(rotary_positions, jnp.int32), (batch, queries))
    written = fork_slots(metadata, batch, queries, first)
    real = written >= 0
    slots = jnp.arange(keys, dtype=jnp.int32)[None, :]
    root = jnp.min(jnp.where(real, positions, jnp.iinfo(jnp.int32).max), axis=-1, keepdims=True)
    rows = jnp.arange(batch)[:, None]
    cached = root - first[:, None] + slots
    held = cached.at[rows, jnp.where(real, written, keys)].set(positions, mode="drop")
    return held.astype(jnp.int32)


def fork_anchor(written: jax.Array, documents: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return `(first_written_slot, continued_document_start_slot)` `[B]` each for cached fork calls."""
    keys = documents.shape[-1]
    written = jnp.asarray(written, jnp.int32)
    first = jnp.min(jnp.where(written >= 0, written, keys), axis=-1)
    slots = jnp.arange(keys, dtype=jnp.int32)[None, :]
    before = slots < first[:, None]
    # The row's last cached document, which the call's first continues (`Append.documents`).
    continued = jnp.max(jnp.where(before, documents, 0), axis=-1, keepdims=True)
    start = jnp.min(jnp.where(before & (documents == continued) & (continued > 0), slots, first[:, None]),
                    axis=-1)
    return first, start


def dense_visibility(mask, documents, causal: bool, window: int | None, valid, runs, places, key_places,
                     queries: int, keys: int, chunk: int | None, *, block_groups=None,
                     image_groups=None, query_slots=None) -> jax.Array:
    """Materialize `[B, 1, queries, keys]` visibility mask, intersecting optional `chunk` blocks: a call's
    own places (`places`) count its keys where they are its queries, a cached call's keys theirs
    (`key_places`, its cache's slots past its queries)."""
    own = places if queries == keys else (places, key_places)
    counted = (places, key_places) if runs is not None else None if valid is None else own
    seen = visibility_mask(queries, keys, causal, window, mask, documents, block_groups=block_groups,
                           image_groups=image_groups, key_valid=valid, key_runs=runs, places=counted,
                           query_slots=query_slots)
    return seen if chunk is None else seen & chunk_mask(places, key_places, chunk)
