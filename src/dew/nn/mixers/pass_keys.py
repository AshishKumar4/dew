"""A looped block's later passes reading their first pass's keys beside their own (the Loop-Pass
Transformer's, arXiv 2610.02383): what a first pass publishes (`PassKV`, `passed`) and the two sources of
keys a later pass's queries attend in one softmax (`sources`, `sourced`), each its own run of keys, laid
one after the other."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.attention import AttentionImpl, chosen_attention
from dew.nn.attention_masks import KeyBits, visibility_mask
from dew.nn.documents import CrossDocuments, document_begins
from dew.nn.kernels.hooks import Hook
from dew.nn.mixer_base import PassKV
from dew.nn.visibility import window_sides

if TYPE_CHECKING:
    from dew.nn.mixers.attention import _Masking


def passed(kv_store: dict, name: str, key: jax.Array, value: jax.Array, places, documents: jax.Array | None,
           prologues: tuple[Hook, Hook] | None) -> tuple[PassKV | None, tuple[Hook, Hook] | None]:
    """The first pass's keys published under `name` where this call is a later pass's, and the call's
    `prologues` over both sources' keys (its key prologue at the first pass's angles, then at its own:
    `PassKV.angles`); else None and the prologues, this first pass's call publishing its own: its keys and
    values as its kernel reads them, its key prologue's angles where it leaves their rotation to its launch,
    each key's place `[B, S]` and document."""
    deferred = prologues is not None and prologues[1].fn is not None
    if name in kv_store:
        shared: PassKV = kv_store[name]
        if prologues is None or not deferred:
            return shared, prologues
        if shared.angles is None:
            raise ValueError("a loop's first pass rotated its keys, which a later pass leaves to its launch")
        query_hook, key_hook = prologues
        *weights, cos, sin = key_hook.sides
        angles = (dataclasses.replace(side, value=_laid_after(early, side.value))
                  for early, side in zip(shared.angles, (cos, sin), strict=True))
        return shared, (query_hook, Hook(key_hook.fn, (*weights, *angles)))
    rows, length = key.shape[:2]
    angles = (prologues[1].sides[-2].value, prologues[1].sides[-1].value) if prologues and deferred else None
    kv_store[name] = PassKV(key, value, jnp.broadcast_to(jnp.asarray(places, jnp.int32), (rows, length)),
                            None if documents is None else jnp.asarray(documents), angles)
    return None, prologues


def _laid_after(early: jax.Array, own: jax.Array) -> jax.Array:
    """A key prologue's angle table `[B or 1, S, 1, P]` of the first pass's keys, then of this pass's,
    their rows broadcast alike."""
    rows = max(early.shape[0], own.shape[0])
    return jnp.concatenate([jnp.broadcast_to(each, (rows, *each.shape[1:])) for each in (early, own)], axis=1)


class Sources(NamedTuple):
    """A later pass's keys, values and their places laid as its two sources one after the other, the
    first pass's first, and, where `sources` states them, each source's runs `[B, S, 2R, 2]`, the keys'
    documents (`CrossDocuments`) and validity, and the first source's keys (`sources`), every run within
    one."""

    key: jax.Array
    value: jax.Array
    key_places: jax.Array
    runs: jax.Array | None = None
    documents: CrossDocuments | None = None
    valid: jax.Array | None = None
    sources: int | None = None


def joined(shared: PassKV, key: jax.Array, value: jax.Array, key_places) -> Sources:
    """The first pass's keys, values and places before this pass's own."""
    rows, keys = key.shape[0], key.shape[-3]
    return Sources(jnp.concatenate([shared.keys, key], axis=-3),
                   jnp.concatenate([shared.values, value], axis=-3),
                   jnp.concatenate([shared.key_places, jnp.broadcast_to(key_places, (rows, keys))], axis=-1))


def sources(shared: PassKV, key: jax.Array, value: jax.Array, key_places, *, documents: jax.Array | None,
            valid: jax.Array | None, runs: jax.Array | None, window: int | None, width: int) -> Sources:
    """The two sources a later pass's query reads (`joined`), each a run of its own: the first pass's keys of
    its causal prefix, and its own pass's of its last `width + 1` tokens (its own among them), each within its
    document (`documents`, whose rows' documents each run together), its layer's causal `window` and the
    call's own `runs` over its keys where given (each run read within either source's bounds); the keys'
    validity each source's (`valid`). The windows count a row's tokens, as a pass's ring of keys holds
    them."""
    laid = joined(shared, key, value, key_places)
    rows, queries, first = key.shape[0], key.shape[-3], shared.keys.shape[-3]
    index = jnp.arange(queries, dtype=jnp.int32)
    begins = jnp.zeros((rows, queries), jnp.int32) if documents is None else document_begins(documents)
    low = (begins if window is None
           else jnp.maximum(begins, index - window_sides(causal=True, sliding_window=window)[0]))
    near, end = jnp.maximum(low, index - width), jnp.broadcast_to(index + 1, (rows, queries))
    if runs is None:
        both = jnp.stack([jnp.stack([low, end], -1), jnp.stack([near + first, end + first], -1)], -2)
    else:
        starts, ends = runs[..., 0], jnp.minimum(runs[..., 1], end[..., None])
        both = jnp.concatenate([jnp.stack([jnp.maximum(starts, low[..., None]), ends], -1),
                                jnp.stack([jnp.maximum(starts, near[..., None]) + first, ends + first], -1)],
                               axis=-2)
    ids = None if documents is None else CrossDocuments(documents, jnp.concatenate(
        [documents if shared.documents is None else shared.documents, documents], axis=-1))
    return laid._replace(runs=both, documents=ids, sources=first,
                         valid=None if valid is None else jnp.concatenate([valid, valid], axis=-1))


def windowed(seen: jax.Array, width: int) -> jax.Array:
    """A later pass's pairwise visibility `[B, 1, S, 2K]` over both sources from what the call shows each
    query of its own keys, `seen` `[B, 1, S, K]`: the first pass's keys of its causal prefix as it shows
    them, its own of its last `width + 1` tokens up to its own, whatever later keys groups or a caller's
    mask show it."""
    queries, keys = seen.shape[-2], seen.shape[-1]
    back = jnp.arange(queries)[:, None] - jnp.arange(keys)[None, :]
    return jnp.concatenate([seen & (back >= 0), seen & (back >= 0) & (back <= width)], axis=-1)


def sourced(masking: _Masking, shared: PassKV | None, width: int | None,
            mask_kernel: Callable[..., AttentionImpl]) -> _Masking:
    """`masking` of a looped block's later pass (its first pass's keys `shared`; itself where None), its
    queries reading one softmax over both sources (`sources`, its own keys' window `width`); a call whose
    visibility a pairwise mask, groups or slots state reads that mask over both (`windowed`), on the kernel
    a materialized mask takes (`mask_kernel`)."""
    if shared is None:
        return masking
    width, runs, documents, groups = width or 0, masking.runs, masking.documents, masking.groups
    if (masking.mask is not None or groups.block_groups is not None or groups.image_groups is not None
            or masking.query_places is not None or masking.query_slots is not None
            or isinstance(runs, KeyBits) or isinstance(documents, CrossDocuments)):
        # What the call shows each query of its own keys, as its attention reads it (`_attended`).
        held = (None if (masking.valid is None and runs is None) or masking.window is None
                else masking.key_places if masking.query_places is None
                else (masking.query_places, masking.key_places))
        seen = visibility_mask(masking.query.shape[1], masking.key.shape[-3], masking.causal, masking.window,
                               masking.mask, documents, block_groups=groups.block_groups,
                               image_groups=groups.image_groups, key_valid=masking.valid, key_runs=runs,
                               places=held, query_slots=masking.query_slots)
        laid = joined(shared, masking.key, masking.value, masking.key_places)
        return masking._replace(
            key=laid.key, value=laid.value, key_places=laid.key_places, causal=False, window=None,
            mask=windowed(seen, width), documents=None, max_segments=None, valid=None, runs=None,
            groups=type(groups)(), query_places=None, query_slots=None,
            implementation=mask_kernel(masking.query, laid.key, decode=False))
    laid = sources(shared, masking.key, masking.value, masking.key_places, documents=documents,
                   valid=masking.valid, runs=runs, window=masking.window, width=width)
    implementation = (masking.implementation if chosen_attention() == 'auto'
                      else mask_kernel(masking.query, laid.key, decode=False))
    return masking._replace(**laid._asdict(), causal=False, window=None, implementation=implementation)
