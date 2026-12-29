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

from dew.layout import counted_back, prefix_sum
from dew.mesh import whole_along
from dew.nn.attention import AttentionImpl
from dew.nn.attention_masks import KeyBits, visibility_mask, whole_beside
from dew.nn.documents import CrossDocuments, document_begins, document_ids, document_mask
from dew.nn.kernels.hooks import NO_HOOK, Hook, prologued
from dew.nn.mixer_base import PassKV
from dew.nn.sharding import placed_alike
from dew.nn.visibility import window_sides

if TYPE_CHECKING:
    from dew.nn.inputs import AttentionMetadata
    from dew.nn.mixers.attention import _Masking


def passed(kv_store: dict, name: str, key: jax.Array, value: jax.Array, places, documents: jax.Array | None,
           prologues: tuple[Hook, Hook] | None, metadata: AttentionMetadata | None
           ) -> tuple[PassKV | None, jax.Array, tuple[Hook, Hook] | None]:
    """The first pass's keys published under `name` where this call is a later pass's, beside the call's
    keys and prologues as both sources take them; else None, the call's keys and prologues as given, this
    first pass's call publishing its own: its keys and values as its kernel reads them, the key prologue its
    launch applies to them (`PassKV.prologue`), each key's place `[B, S]` and document. Where both sources'
    keys take one rotation alone in the launch (normed before it), that rotation runs over both laid one
    after the other, each at its own angles; where their prologues stand apart (one call's keys rotated, the
    other's to be, as a call's route takes them; a norm's weight of each call's own), each source's keys
    take their own prologue before it, the queries' still the launch's. A first pass publishes its keys'
    validity as its call states it (`PassKV.valid`: its tokens' own and the keys its coordinates `metadata`
    hide), which a later pass reads of the first source beside its own call's."""
    own = None if prologues is None or prologues[1].fn is None else prologues[1]
    if name not in kv_store:
        rows, length = key.shape[:2]
        hidden = None if metadata is None or metadata.key_valid is None else jnp.asarray(metadata.key_valid,
                                                                                         bool)
        kv_store[name] = PassKV(key, value, jnp.broadcast_to(jnp.asarray(places, jnp.int32), (rows, length)),
                                None if documents is None else jnp.asarray(documents), own,
                                _both_valid(real_tokens(metadata, documents), hidden))
        return None, key, prologues
    shared: PassKV = kv_store[name]
    first = shared.prologue
    if first is None and own is None:
        return shared, key, prologues
    if (prologues is not None and first is not None and own is not None and first.fn == own.fn
            and len(first.sides) == len(own.sides) == 2):
        # Each a rotation alone (its keys normed before it), its operands each source's own angles.
        return shared, key, (prologues[0], Hook(own.fn, tuple(
            dataclasses.replace(side, value=_laid_after(early.value, side.value))
            for early, side in zip(first.sides, own.sides, strict=True))))
    shared = shared._replace(prologue=None, keys=shared.keys if first is None else prologued(
        shared.keys, first.fn, first.sides))
    key = key if own is None else prologued(key, own.fn, own.sides)
    return shared, key, None if prologues is None else (prologues[0], NO_HOOK)


def _both_valid(one: jax.Array | None, other: jax.Array | None) -> jax.Array | None:
    """Two validities `[B, S]` of one set of keys together, a key valid where both hold it; None where
    neither restricts."""
    return other if one is None else one if other is None else one & other


def _laid_after(early: jax.Array, own: jax.Array) -> jax.Array:
    """A key prologue's angle table `[B or 1, S, 1, P]` of the first pass's keys, then of this pass's,
    their rows broadcast alike."""
    rows = max(early.shape[0], own.shape[0])
    return jnp.concatenate([jnp.broadcast_to(each, (rows, *each.shape[1:])) for each in (early, own)], axis=1)


def both(values: jax.Array, shared: PassKV | None) -> jax.Array:
    """`values` stated over a call's own keys `[..., K]` (its position bias) as a later pass reads them over
    its two sources (`joined`): the first pass's keys, of the call's own tokens, then its own; `values`
    themselves where the call reads its own keys alone (`shared` None) or every key alike (a scalar, or a
    key axis of one, broadcast over both)."""
    if shared is None or jnp.ndim(values) == 0 or jnp.shape(values)[-1] == 1:
        return values
    return jnp.concatenate([values, values], axis=-1)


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


def real_tokens(metadata: AttentionMetadata | None, segment_ids) -> jax.Array | None:
    """A call's tokens' own validity `[B, S]`, from its coordinates' validity and its packed documents (an id
    of 0 a padding slot's, `counted_places`), before a caller's key validity or mask narrows what it shows or
    replaces its documents: what a later pass's windows count, on either branch (`sources`, `windowed`);
    None where every slot is real."""
    valid = None if metadata is None or metadata.valid is None else jnp.asarray(metadata.valid, bool)
    ids = (None if segment_ids is None or isinstance(segment_ids, CrossDocuments)
           else jnp.asarray(segment_ids) != 0)
    return ids if valid is None else valid if ids is None else valid & ids


def counted(real: jax.Array) -> jax.Array:
    """Each slot's count of the real tokens up to it `[B, S]` (`real` `[B, S]`), a padding slot the count
    before it: what a pass's runs count back by (`counted_places`' differences within a document, read along
    the whole row), so a padding hole in the row widens no window."""
    return prefix_sum(real, dtype=jnp.int32)


def _back(counts: jax.Array | None, by: int, index: jax.Array) -> jax.Array:
    """Each slot's first slot `[B, S]` whose count (`counted`) is at least its own less `by`: where a window
    of `by` real tokens back from it begins, each row searched whole (`layout.counted_back`); its `index`
    less `by` `[S]` where every slot is real (`counts` None), no count taken."""
    if counts is None:
        return jnp.maximum(index - by, 0)
    return counted_back(counts, by)


def sources(shared: PassKV, key: jax.Array, value: jax.Array, key_places, *, documents: jax.Array | None,
            valid: jax.Array | None, real: jax.Array | None, runs: jax.Array | None, window: int | None,
            width: int) -> Sources:
    """The two sources a later pass's query reads (`joined`), each a run of its own: the first pass's keys of
    its causal prefix, and its own pass's of its last `width + 1` real tokens (its own among them), each
    within its document (`documents`, whose rows' documents each run together, `document_begins`), its
    layer's causal `window` and the call's own `runs` over its keys where given (each run read within either
    source's bounds); the keys' validity each source's (`valid`, a caller's hidden keys among them). The
    windows count a row's real tokens (`real`, the tokens' validity, and `documents`, `counted`), as a pass's
    ring of keys holds them and its places count them, a padding slot none, a hidden key one."""
    laid = joined(shared, key, value, key_places)
    rows, queries, first = key.shape[0], key.shape[-3], shared.keys.shape[-3]
    index = jnp.arange(queries, dtype=jnp.int32)
    held = None if real is None else jnp.broadcast_to(real, (rows, queries))
    if documents is None:
        begins = jnp.zeros((rows, queries), jnp.int32)
    else:
        # A call's documents state their padding in `real` (`real_tokens`): never None beside them.
        assert held is not None
        begins = document_begins(documents, held)
    counts = None if held is None else counted(held)
    low = (begins if window is None else jnp.maximum(
        begins, _back(counts, window_sides(causal=True, sliding_window=window)[0], index)))
    # Each query's bounds placed alike, as its counts lie (a split row's share each, `placed_alike`), so
    # its runs stack where an Explicit axis splits the sequence.
    low, near, end = placed_alike([low, jnp.maximum(low, _back(counts, width, index)),
                                   jnp.broadcast_to(index + 1, (rows, queries))])
    if runs is None:
        both = jnp.stack([jnp.stack([low, end], -1), jnp.stack([near + first, end + first], -1)], -2)
    else:
        starts, ends = runs[..., 0], jnp.minimum(runs[..., 1], end[..., None])
        both = jnp.concatenate([jnp.stack([jnp.maximum(starts, low[..., None]), ends], -1),
                                jnp.stack([jnp.maximum(starts, near[..., None]) + first, ends + first], -1)],
                               axis=-2)
    ids = None if documents is None else CrossDocuments(documents, jnp.concatenate(
        [documents if shared.documents is None else shared.documents, documents], axis=-1))
    first_valid = _both_valid(shared.valid, valid)
    return laid._replace(runs=both, documents=ids, sources=first, valid=None if first_valid is None else (
        jnp.concatenate([first_valid, jnp.ones_like(first_valid) if valid is None else valid], axis=-1)))


def windowed(seen: jax.Array, prior: jax.Array, width: int, real: jax.Array | None,
             first: jax.Array | None) -> jax.Array:
    """A later pass's pairwise visibility `[B, 1, S, 2K]` over both sources from what the call shows each
    query of its own keys, `seen` `[B, 1, S, K]`, and of its first pass's, `prior` (`seen` within the
    documents those keys' own ids state): the first pass's keys of its causal prefix as it shows them, its
    own of its last `width + 1` real tokens up to its own, counted as `sources` counts them (the tokens'
    validity `real`, `counted`; by index where every slot is real), never by the places a caller's mask
    states, whatever later keys groups or a caller's mask show it; the first pass's keys its own call hid
    (`first`, `PassKV.valid`) none."""
    queries, keys = seen.shape[-2], seen.shape[-1]
    index = jnp.arange(keys, dtype=jnp.int32)
    prefix = (index[:queries, None] >= index[None, :])[None, None]
    held = index[None] if real is None else counted(jnp.broadcast_to(real, (seen.shape[0], keys)))
    near = (held[:, :queries, None] - held[:, None, :] <= width)[:, None]
    early = prior & prefix if first is None else prior & prefix & first[:, None, None, :]
    return jnp.concatenate([early, seen & prefix & near], axis=-1)


def sourced(masking: _Masking, shared: PassKV | None, width: int | None,
            mask_kernel: Callable[..., AttentionImpl], metadata: AttentionMetadata | None,
            segment_ids) -> _Masking:
    """`masking` of a looped block's later pass (its first pass's keys `shared`; itself where None), its
    queries reading one softmax over both sources (`sources`, its own keys' window `width`); a call whose
    visibility a pairwise mask, groups or slots state reads that mask over both (`windowed`), on the kernel
    a materialized mask takes (`mask_kernel`). Both count the windows by the tokens' own validity, read once
    of the call's coordinates `metadata` and its documents `segment_ids` (`real_tokens`), and both read a
    first-pass key within the query's document as each pass packed it: the call's documents and the key's
    own (`PassKV.documents`), as `sources` lays both sources' ids."""
    if shared is None:
        return masking
    width, runs, documents, groups = width or 0, masking.runs, masking.documents, masking.groups
    real = real_tokens(metadata, segment_ids)
    if (masking.mask is not None or groups.block_groups is not None or groups.image_groups is not None
            or masking.query_places is not None or masking.query_slots is not None
            or isinstance(runs, KeyBits) or isinstance(documents, CrossDocuments)):
        held = (None if (masking.valid is None and runs is None) or masking.window is None
                else masking.key_places if masking.query_places is None
                else (masking.query_places, masking.key_places))
        # Each operand of its pairwise visibility a key's side reads whole beside the queries' sequence,
        # settled once (`whole_beside`; a caller's mask along its keys alone): an Explicit axis splitting it
        # would place each visibility and the counts' differences on it twice, a query's side and a key's.
        # A query's own (its runs, its slots) and a mask's queries stay as they lie.
        mask = None if masking.mask is None else whole_along(masking.mask, -1)
        documents, valid, held, blocks, images, real, first_ids, first_valid = whole_beside(masking.query, (
            documents, masking.valid, held, groups.block_groups, groups.image_groups, real, shared.documents,
            shared.valid))
        # What the call shows each query of its own keys, as its attention reads it (`_attended`).
        seen = visibility_mask(masking.query.shape[1], masking.key.shape[-3], masking.causal, masking.window,
                               mask, documents, block_groups=blocks, image_groups=images, key_valid=valid,
                               key_runs=runs, places=held, query_slots=masking.query_slots)
        # Its first pass's keys by their own documents too, never the call's alone (`sources`' ids).
        prior = seen if documents is None or first_ids is None else seen & document_mask(
            CrossDocuments(document_ids(documents)[0], first_ids))[:, None]
        laid = joined(shared, masking.key, masking.value, masking.key_places)
        return masking._replace(
            key=laid.key, value=laid.value, key_places=laid.key_places, causal=False, window=None,
            mask=windowed(seen, prior, width, real, first_valid), documents=None, max_segments=None,
            valid=None, runs=None,
            groups=type(groups)(), query_places=None, query_slots=None,
            implementation=mask_kernel(masking.query, laid.key, decode=False))
    laid = sources(shared, masking.key, masking.value, masking.key_places, documents=documents,
                   valid=masking.valid, real=real, runs=runs, window=masking.window, width=width)
    # The call's own request, its kernel reading both sources' runs, or the mask they mean where it reads
    # none (`attention._attention_kernel`: cuDNN's dense bias where it is named).
    return masking._replace(**laid._asdict(), causal=False, window=None)
