"""A looped block's later passes reading their first pass's keys beside their own (the Loop-Pass
Transformer's, arXiv 2610.02383): what a first pass publishes (`PassKV`, `passed`) and the two sources of
keys a later pass's queries attend in one softmax (`sources`, `sourced`), each its own run of keys, laid
one after the other. Over a cache a first pass publishes none: a later pass reads its first pass's store of
its layer where it lies (`opened`, `kv_rings.FIRST_PASS`) and keeps its own keys of its window alone, in a
ring (`ringed`, `kv_rings.ring_written`), which its queries read beside that store (`cached`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
from flax import linen as nn
from jax.experimental import checkify

from dew._rime import composites
from dew.layout import counted_back, counted_whole, prefix_sum
from dew.mesh import whole_along
from dew.nn.attention import AttentionImpl
from dew.nn.attention_masks import KeyBits, visibility_mask, whole_beside
from dew.nn.documents import CrossDocuments, document_begins, document_ids, document_mask
from dew.nn.kernels.hooks import NO_HOOK, Hook, prologued
from dew.nn.kv_cache import (
    Append,
    CacheSpec,
    KVSpec,
    KVStore,
    cache_positions,
    compute_dtype,
    open_kv_cache,
    rotated,
)
from dew.nn.kv_rings import (
    FIRST_PASS,
    LaterPublished,
    Reading,
    in_later_pass,
    publish_later,
    ring_places,
    ring_spec,
    ring_written,
)
from dew.nn.mixer_base import PassKV
from dew.nn.precision import at_least_fp32
from dew.nn.sharding import placed_alike
from dew.nn.visibility import window_sides

if TYPE_CHECKING:
    from dew.nn.inputs import AttentionMetadata
    from dew.nn.mixers.attention import CausalSelfAttention, _Masking


class OwnWindow(NamedTuple):
    """A later pass's own keys and values in a cached call (`ringed`): its ring's as the call entered it, then
    the call's, its keys in its first pass's store's basis (`KVStore.rotation`), and each one's place `[B,
    M]`, -1 where none is held."""

    keys: jax.Array
    values: jax.Array
    places: jax.Array


class FirstPass(nn.Module):
    """A later pass's reading of its first pass's store at its layer (`kv_rings.FIRST_PASS`), as `spec`
    states it."""

    spec: KVSpec

    @nn.compact
    def __call__(self) -> KVStore:
        return KVStore.open(self, self.spec)


def ring(module: CausalSelfAttention, rows: int, window: int) -> CacheSpec:
    """The ring a later pass keeps of its own keys of its `window` (`kv_rings.ring_spec`), `window + 1`
    slots a row, as `module` computes its keys and values."""
    ctx = module.ctx
    return ring_spec(rows, window + 1, ctx.num_kv_heads, ctx.head_dim, module.value_dim,
                     compute_dtype(module, ctx.dtype))


def opened(module: CausalSelfAttention, spec: KVSpec, key, *, valid) -> tuple[jax.Array, Append]:
    """A cached call's slots of its tokens and its store (`kv_cache.open_kv_cache`, as `spec` states it); a
    loop's later pass's (`kv_rings.in_later_pass`) its first pass's store shown it (`kv_rings.FIRST_PASS`),
    read alone (`Reading`), beside its own: its ring (`ringed`), or where other layers share its keys its
    own store whole (`Reading.own`)."""
    if module.ctx.pass_kv is None or not in_later_pass():
        return open_kv_cache(module, spec, key, valid=valid)
    first = FirstPass(spec, name=FIRST_PASS)()
    if module.ctx.kv_store_key is None:
        positions = cache_positions(module, key.shape[0], key.shape[1], valid)
        return positions, Reading(first, positions)
    positions, own = open_kv_cache(module, spec, key, valid=valid)
    return positions, Reading(first, positions, own)


def shared_entry(module: CausalSelfAttention, kv_store: dict) -> tuple:
    """What a layer sharing another's keys reads of them: in a loop's later pass its provider's first pass's
    where the provider is a later pass's too (`kv_rings.LaterPublished`), else the provider's publication."""
    held = kv_store[module.ctx.kv_store_key]
    return held.first if isinstance(held, LaterPublished) else held


def published(module: CausalSelfAttention, kv_store: dict | None, key: jax.Array, value: jax.Array, places,
              slots, documents: jax.Array | None, prologues: tuple[Hook, Hook] | None, decode: bool, append,
              metadata: AttentionMetadata | None
              ) -> tuple[PassKV | OwnWindow | None, jax.Array, tuple[Hook, Hook] | None]:
    """What a looped block's later pass reads beside its own keys, with the call's keys and prologues as both
    take them: its first pass's publication in an uncached call (`MixerContext.pass_kv`, `passed`), its keys
    at their tokens' `places`; over a cache its own keys of its window (`ringed`, beside its first pass's
    store, `opened`), or a layer sharing another's keys its provider's (`shared_window`), at their cache's
    `slots` (a sharer's its provider's), whatever places its tokens lie at; else None, a first pass's, whose
    cached call publishes none. A first pass publishes its keys' validity as its call's coordinates
    `metadata` state it (`passed`)."""
    window = module.ctx.pass_kv_window
    if isinstance(append, Reading) and window is not None:
        return ringed(module, kv_store, key, value, append, window), key, prologues
    if decode and module.ctx.kv_shared and window is not None and kv_store is not None and in_later_pass():
        return shared_window(kv_store, module.ctx.kv_store_key, key, value, slots, window), key, prologues
    name = module.ctx.pass_kv
    if name is None or kv_store is None or decode:
        return None, key, prologues
    if module.qsa is not None:
        raise ValueError(f"{module.name}: a later pass reads its first pass's keys (`pass_kv`) in a layer "
                         "choosing no keys of its own (QSA's)")
    return passed(kv_store, name, key, value, places, documents, prologues, metadata)


def ringed(module: CausalSelfAttention, kv_store: dict | None, key: jax.Array, value: jax.Array,
           append: Reading, window: int) -> OwnWindow:
    """A later pass's own keys of its `window` in a cached call, in its first pass's store's basis: its ring's
    as the call entered it, then the call's (`kv_rings.ring_written`), the ring left keeping each row's
    last `window + 1` places; or, where other layers share its keys, its own store's at those places, written
    whole (`Reading.own`), and published for them (`kv_rings.LaterPublished.window`). QSA chooses keys of
    its own of one store, which no later pass reads beside another: refused by name."""
    if module.qsa is not None:
        raise ValueError(f"{module.name}: a later pass's cached call reads its first pass's store beside its "
                         "own keys, which QSA's chosen keys read as one store")
    if append.own is not None:
        own = _windowed(*append.own(key, value), append.positions, window)
        if kv_store is not None:
            publish_later(kv_store, module.ctx.kv_store_key, window=own)
        return own
    keys, values, places = ring_written(module, ring(module, key.shape[0], window), key, value,
                                         append.positions)
    rotation = append.store.rotation
    return OwnWindow(keys if rotation is None else rotated(keys, rotation), values, places)


def shared_window(kv_store: dict, name: str | None, key: jax.Array, value: jax.Array, positions, window: int
                  ) -> OwnWindow:
    """A later pass's own keys of its `window` where its layer shares another's (`name`'s) keys: its
    provider's, a later pass's own (`ringed`), else the provider's keys `key` and `value` at those places,
    which every pass reads alike (a provider before the block), so both sources hold the recent ones."""
    held = kv_store.get(name)
    if isinstance(held, LaterPublished) and held.window is not None:
        return held.window
    return _windowed(key, value, positions, window)


def _windowed(keys: jax.Array, values: jax.Array, positions: jax.Array, window: int) -> OwnWindow:
    """A store's keys and values `[B, K, ...]` at the places a ring of `window + 1` held as the call
    `positions` `[B, S]` entered it, then at the call's (`OwnWindow`)."""
    count = jnp.max(positions, axis=1) + 1
    before = count - jnp.sum(positions >= 0, axis=1, dtype=count.dtype)
    places = jnp.concatenate([ring_places(before, window + 1), positions], axis=1)
    at = jnp.clip(places, 0, keys.shape[1] - 1)[..., None, None]
    return OwnWindow(jnp.take_along_axis(keys, at, axis=1), jnp.take_along_axis(values, at, axis=1), places)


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


def both(values: jax.Array, shared: PassKV | OwnWindow | None) -> jax.Array:
    """`values` stated over a call's own keys `[..., K]` (its position bias) as a later pass reads them over
    its two sources (`joined`): the first pass's keys, of the call's own tokens, then its own; over a cache
    the store's slots, then its own keys' at theirs (`cached`); `values` themselves where the call reads
    its own keys alone (`shared` None) or every key alike (a scalar, or a key axis of one, broadcast over
    both)."""
    if shared is None or jnp.ndim(values) == 0 or jnp.shape(values)[-1] == 1:
        return values
    if isinstance(shared, OwnWindow):
        # A row's own keys' at their slots, its values laid over the call's rows as a score's `[B or 1,
        # H or 1, Q or 1, K]`, one of fewer axes broadcast from the right (`[Q, K]` every row's and head's).
        values = jnp.reshape(values, (*(1,) * (4 - jnp.ndim(values)), *jnp.shape(values)))
        rows, own = shared.places.shape
        laid = jnp.broadcast_to(values, (rows, *values.shape[1:]))
        at = jnp.clip(shared.places, 0, laid.shape[-1] - 1).reshape(rows, 1, 1, own)
        return jnp.concatenate([laid, jnp.take_along_axis(
            laid, jnp.broadcast_to(at, (*laid.shape[:-1], own)), axis=-1)], axis=-1)
    return jnp.concatenate([values, values], axis=-1)


def stored(shared: PassKV | OwnWindow | None, keys: int) -> int:
    """Of a call's `keys`, those of its store: a later pass's cached call's beside its own of its window
    (`cached`), every one else."""
    return keys - shared.places.shape[1] if isinstance(shared, OwnWindow) else keys


def slots(shared: PassKV | OwnWindow | None, keys: int) -> jax.Array:
    """A cached call's `keys`' slots: its store's in order, then a later pass's own keys' (`cached`, -1 where
    none is held)."""
    if not isinstance(shared, OwnWindow):
        return jnp.arange(keys)
    rows, own = shared.places.shape
    return jnp.concatenate([jnp.broadcast_to(jnp.arange(keys - own), (rows, keys - own)), shared.places], -1)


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


def _run_backs(real: jax.Array | None, starts: jax.Array, ends: jax.Array, by: int) -> jax.Array:
    """Each run's first slot `[B, S, R]` of the last `by + 1` real tokens its query sees over its runs (slots
    `starts` to `ends`, in order, the query's last): a window counted over what the query sees, its visible
    ancestry, so a slot the row holds between two of its runs (a fork's sibling's) widens none of it. The
    row's real tokens `real` `[B, S]` (`counted`), every slot one where None; each row's count read whole
    (`layout.counted_whole`), its answers placed as the runs lie where an Explicit axis splits the
    sequence."""
    total = None if real is None else counted_whole(counted(real))

    def before(at: jax.Array) -> jax.Array:
        # The real tokens before each slot `at`.
        return at if total is None else total.before(at)

    taken = jnp.maximum(before(ends) - before(starts), 0)
    after = jnp.flip(jnp.cumsum(jnp.flip(taken, -1), -1), -1) - taken
    # A run's share of the window: what its later runs leave of it, from the first slot that many lie after.
    goal = before(ends) - jnp.maximum(by + 1 - after, 0)
    found = goal if total is None else total.reaching(goal)
    return jnp.clip(found, starts, ends)


def sources(shared: PassKV, key: jax.Array, value: jax.Array, key_places, *, documents: jax.Array | None,
            valid: jax.Array | None, real: jax.Array | None, runs: jax.Array | None, window: int | None,
            width: int) -> Sources:
    """The two sources a later pass's query reads (`joined`), each a run of its own: the first pass's keys of
    its causal prefix, and its own pass's of its last `width + 1` real tokens (its own among them), each
    within its document (`documents`, whose rows' documents each run together, `document_begins`), its
    layer's causal `window` and the call's own `runs` over its keys where given (each run read within either
    source's bounds); the keys' validity each source's (`valid`, a caller's hidden keys among them). The
    windows count a row's real tokens (`real`, the tokens' validity, and `documents`, `counted`), as a pass's
    ring of keys holds them and its places count them, a padding slot none, a hidden key one; under `runs`
    those its query sees, over its runs (`_run_backs`: a fork's ancestry, never a sibling between)."""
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
    end = jnp.broadcast_to(index + 1, (rows, queries))
    if runs is None:
        counts = None if held is None else counted(held)
        low = (begins if window is None else jnp.maximum(
            begins, _back(counts, window_sides(causal=True, sliding_window=window)[0], index)))
        # Each query's bounds placed alike, as its counts lie (a split row's share each, `placed_alike`), so
        # its runs stack where an Explicit axis splits the sequence.
        low, near, end = placed_alike([low, jnp.maximum(low, _back(counts, width, index)), end])
        both = jnp.stack([jnp.stack([low, end], -1), jnp.stack([near + first, end + first], -1)], -2)
    else:
        # A call's runs its visibility (its forks', a caller's): each window counted over what they show.
        starts, ends = runs[..., 0], jnp.minimum(runs[..., 1], end[..., None])
        lows = begins[..., None] if window is None else jnp.maximum(begins[..., None], _run_backs(
            held, starts, ends, window_sides(causal=True, sliding_window=window)[0]))
        nears = jnp.maximum(lows, _run_backs(held, starts, ends, width))
        both = jnp.concatenate([jnp.stack([jnp.maximum(starts, lows), ends], -1),
                                jnp.stack([jnp.maximum(starts, nears) + first, ends + first], -1)], axis=-2)
    ids = None if documents is None else CrossDocuments(documents, jnp.concatenate(
        [documents if shared.documents is None else shared.documents, documents], axis=-1))
    first_valid = _both_valid(shared.valid, valid)
    return laid._replace(runs=both, documents=ids, sources=first, valid=None if first_valid is None else (
        jnp.concatenate([first_valid, jnp.ones_like(first_valid) if valid is None else valid], axis=-1)))


def windowed(seen: jax.Array, prior: jax.Array, width: int, real: jax.Array | None,
             first: jax.Array | None) -> jax.Array:
    """A later pass's pairwise visibility `[B, 1, S, 2K]` over both sources from what the call shows each
    query of its own keys, `seen` `[B, 1, S, K]`, and of its first pass's, `prior` (`seen` within the
    documents those keys' own ids state): the first pass's keys of its causal prefix as it shows them, its own
    of the last `width + 1` real tokens (`real`, the tokens' validity) up to its own that it sees, counted
    over what it sees as `sources` counts them over a call's runs (a fork's ancestry, never a sibling
    between), never by the places a caller's mask states; the first pass's keys its own call hid
    (`first`, `PassKV.valid`) none."""
    queries, keys = seen.shape[-2], seen.shape[-1]
    index = jnp.arange(keys, dtype=jnp.int32)
    prefix = (index[:queries, None] >= index[None, :])[None, None]
    visible = seen & prefix
    if real is not None:
        visible = visible & jnp.broadcast_to(real, (seen.shape[0], keys))[:, None, None, :]
    early = prior & prefix if first is None else prior & prefix & first[:, None, None, :]
    return jnp.concatenate([early, in_window(visible, width)], axis=-1)


def in_window(visible: jax.Array, width: int, ring: jax.Array | None = None) -> jax.Array:
    """Of the keys each query sees `visible` `[..., Q, M]`, those of its window: the last `width + 1` it
    sees, each key's count of the keys the query sees from its place to its own at most `width + 1`. A later
    pass's one rule for its own keys, counted over what its query sees whatever a caller's mask, runs or forks
    hide: an uncached call's over its own keys in their places' order (`windowed`), a cached call's over its
    ring's keys at the places `ring` `[B, R]` states (`kv_rings.ring_places`: slot `s` its place modulo `R`,
    the oldest at the slot after the newest) and then its own in order (`cached`). The ring's are laid
    oldest first for the one count over both, their window laid back in the ring's own order."""
    if ring is None:
        return visible & (_counted_back(visible) <= width + 1)
    size = ring.shape[-1]
    oldest = (jnp.max(ring, axis=-1) + 1) % size
    turned = (oldest[:, None] + jnp.arange(size)) % size
    laid = jnp.concatenate([jnp.take_along_axis(visible[..., :size], _over_queries(turned, visible), axis=-1),
                            visible[..., size:]], axis=-1)
    window = laid & (_counted_back(laid) <= width + 1)
    back = (jnp.arange(size) - oldest[:, None]) % size
    return jnp.concatenate([jnp.take_along_axis(window[..., :size], _over_queries(back, visible), axis=-1),
                            window[..., size:]], axis=-1)


def _counted_back(visible: jax.Array) -> jax.Array:
    """Each key's count of the keys its query sees `visible` `[..., M]` from it to the last, in order."""
    return jnp.flip(jnp.cumsum(jnp.flip(visible, -1), -1, dtype=jnp.int32), -1)


def _over_queries(slots: jax.Array, visible: jax.Array) -> jax.Array:
    """A row's ring slots `slots` `[B, R]` laid over `visible`'s heads and queries `[B, H or 1, Q, R]`."""
    return jnp.broadcast_to(slots[:, None, None], (*visible.shape[:3], slots.shape[-1]))


def sourced(module: CausalSelfAttention, masking: _Masking, shared: PassKV | OwnWindow | None,
            metadata: AttentionMetadata | None, segment_ids, mask_kernel: Callable[..., AttentionImpl]
            ) -> _Masking:
    """`masking` of `module`'s looped block's later pass (its first pass's keys `shared`, or over a cache its
    own keys of its window beside its first pass's store, `cached`; itself where None), its queries reading
    one softmax over both sources (`sources`, its own keys' window `MixerContext.pass_kv_window`); a call
    whose visibility a pairwise mask, groups or slots state reads that mask over both (`windowed`), on the
    kernel a materialized mask takes (`mask_kernel`). Both count the windows by the tokens' own validity,
    read once of the call's coordinates `metadata` and its documents `segment_ids` (`real_tokens`); a cache
    counts them by its slots, a row's real tokens'. Both read a first-pass key within the query's document
    as each pass packed it: the call's documents and the key's own (`PassKV.documents`), as `sources` lays
    both sources' ids."""
    if shared is None:
        return masking
    width = module.ctx.pass_kv_window or 0
    runs, documents, groups = masking.runs, masking.documents, masking.groups
    if isinstance(shared, OwnWindow):
        stated = metadata is not None and any(given is not None for given in (
            metadata.pairwise_mask, metadata.key_runs, metadata.key_valid))
        return cached(masking, shared, width, mask_kernel, module.ctx.attn_logit_softcap, stated=stated)
    real = real_tokens(metadata, segment_ids)
    if (masking.mask is not None or groups.block_groups is not None or groups.image_groups is not None
            or masking.query_places is not None or masking.query_slots is not None
            or isinstance(runs, KeyBits) or isinstance(documents, CrossDocuments)):
        laid = joined(shared, masking.key, masking.value, masking.key_places)
        seen, documents, (real, first_ids, first_valid) = _seen(masking, real, shared.documents, shared.valid)
        # Its first pass's keys by their own documents too, never the call's alone (`sources`' ids).
        prior = seen if documents is None or first_ids is None else seen & document_mask(
            CrossDocuments(document_ids(documents)[0], first_ids))[:, None]
        return _masked(masking, laid.key, laid.value, laid.key_places,
                       windowed(seen, prior, width, real, first_valid),
                       mask_kernel(masking.query, laid.key, decode=False))
    laid = sources(shared, masking.key, masking.value, masking.key_places, documents=documents,
                   valid=masking.valid, real=real, runs=runs, window=masking.window, width=width)
    # The call's own request, its kernel reading both sources' runs, or the mask they mean where it reads
    # none (`attention._attention_kernel`: cuDNN's dense bias where it is named).
    return masking._replace(**laid._asdict(), causal=False, window=None)


def cached(masking: _Masking, own: OwnWindow, width: int, mask_kernel: Callable[..., AttentionImpl],
           softcap: float | None, *, stated: bool = False) -> _Masking:
    """`masking` of a later pass's cached call over its first pass's store (`opened`), its queries reading one
    softmax over that store's keys of their causal prefix as their first pass's queries see them and their
    own keys of their window (`own`): of the store's slots a query sees, the last `width + 1` up to its own
    (`in_window`, as its uncached call counts them, `windowed`; a cache's places count a row's real tokens),
    each at its place. A key of its own is the first pass's at the same place, of the same token, so it lies
    where that one does to every query (its document, groups), its window aside. `own` holds the call's keys
    and its ring's, its row's last `width + 1` places before the call: every key of a window whose query sees
    each of those (a step, a chunk, a padding hole, a document's start, a tree's forks, none of which states
    a visibility over the cache's slots). A caller's visibility over those slots (`stated`: a pairwise mask,
    runs or key validity) may hide some of them, its window then reaching places the ring no longer holds:
    its call is a checked one (`checkify.check`, the contract `CausalTransformer.__call__` states, as Dew's
    generation and serving run), refused where a window reaches such a place, on par wherever it does not. A
    step's query keeps its first pass's store's cursor and reads its own keys as the softmax's state before
    that store's first key (`carried`): its decode reads the store where it lies, the two sources apart
    (`_attended`'s plain step); any other call reads both laid one after the other."""
    rows, queries, keys = own.keys.shape[0], masking.query.shape[1], masking.key.shape[-3]
    asked = own.places[:, -queries:]
    # The first pass's keys of the query's causal prefix alone, whatever later keys its blocks show it.
    seen = _seen(masking)[0] & (jnp.arange(keys) <= asked[..., None])[:, None]
    at = jnp.clip(own.places, 0, keys - 1)
    visible = jnp.take_along_axis(seen, jnp.broadcast_to(at[:, None, None], (*seen.shape[:3], at.shape[-1])),
                                  axis=-1) & (own.places >= 0)[:, None, None, :]
    # A call's own keys hold one run of places, the ring's last `width + 1` before the call's, so a held key's
    # count never passes a place they lack: counted over them alone, a step reads its window's keys and the
    # call's, never the store's length.
    mine = in_window(visible, width, own.places[:, :own.places.shape[1] - queries])
    if stated:
        checkify.check(jnp.all(_held(seen, mine, own.places, width)), WINDOW_EVICTED.format(width + 1))
    places = jnp.broadcast_to(masking.key_places, (rows, keys))
    key = jnp.concatenate([masking.key, own.keys], axis=-3)
    laid = _masked(masking, key, jnp.concatenate([masking.value, own.values], axis=-3),
                   jnp.concatenate([places, jnp.take_along_axis(places, at, axis=-1)], axis=-1),
                   jnp.concatenate([seen, mine], axis=-1), mask_kernel(masking.query, key, decode=True))
    # A step whose store a caller's mask, validity, runs or forks read is no plain step: it reads both laid.
    if queries > 1 or masking.mask is not masking.cursor:
        return laid
    return laid._replace(carried=carried(masking.query, own, mine, softcap))


def _held(seen: jax.Array, mine: jax.Array, places: jax.Array, width: int) -> jax.Array:
    """Whether each query's window of its own keys is wholly held `[B, H or 1, Q]`: it sees `width + 1` of
    its held keys (`mine`), or no slot of the store older than they are (`seen`, the store's `[B, H or 1, Q,
    K]`), its window then reaching no place the ring has dropped."""
    lowest = jnp.min(jnp.where(places >= 0, places, seen.shape[-1]), axis=-1)
    older = jnp.any(seen & (jnp.arange(seen.shape[-1]) < lowest[:, None])[:, None, None, :], axis=-1)
    return (jnp.sum(mine, axis=-1) >= width + 1) | ~older


WINDOW_EVICTED = ("a later pass's cached call reads its own keys of its window from a ring of its row's "
                  "last {} places, and a caller's visibility over its cache shows a query older keys of its "
                  "window, which the ring no longer holds: state no visibility over earlier calls' slots, or "
                  "run the call uncached")
"""`cached`'s refusal of a window reaching places its ring no longer holds, the ring's size its argument."""


def carried(query: jax.Array, own: OwnWindow, seen: jax.Array, softcap: float | None) -> composites.Carried:
    """A step's own keys of its window (`own`, those `seen` `[B, H or 1, 1, M]`) as the softmax's state
    before its first pass's store's first key (`composites.Carried`): their largest logit (scaled and
    capped as a decode scores them), their weights' sum and their weighed values, `[B, H, 1]` and `[B, 1,
    H, Dv]`, which Rime's decode starts from (`attention_rime.decode`'s `carried`)."""
    heads, width = query.shape[2:]
    groups, wide = heads // own.keys.shape[2], at_least_fp32(query.dtype)
    logits = jnp.einsum("bqhd,bmhd->bhqm", query.astype(wide),
                        jnp.repeat(own.keys, groups, axis=2).astype(wide)) * jnp.asarray(width ** -0.5, wide)
    if softcap is not None:
        logits = softcap * jnp.tanh(logits / softcap)
    logits = jnp.where(seen, logits, -jnp.inf)
    peak = jnp.max(logits, axis=-1)
    weights = jnp.exp(logits - jnp.where(jnp.isfinite(peak), peak, 0.0)[..., None])
    values = jnp.repeat(own.values, groups, axis=2).astype(wide)
    return composites.Carried(peak, jnp.sum(weights, axis=-1), jnp.einsum("bhqm,bmhd->bqhd", weights, values))


def _seen(masking: _Masking, *beside) -> tuple[jax.Array, jax.Array | CrossDocuments | None, list]:
    """What a call shows each query of its own keys `[B or 1, H or 1, S, K]`, as its attention reads it
    (`_attended`), each operand of it a key's side reads whole beside the queries' sequence, settled once
    (`whole_beside`; a caller's mask along its keys alone): an Explicit axis splitting it would place each
    visibility and the counts' differences on it twice, a query's side and a key's; a query's own (its runs,
    its slots) and a mask's queries stay as they lie. Beside it, the documents it read so and each of
    `beside` read so too."""
    groups = masking.groups
    held = (None if (masking.valid is None and masking.runs is None) or masking.window is None
            else masking.key_places if masking.query_places is None
            else (masking.query_places, masking.key_places))
    mask = None if masking.mask is None else whole_along(masking.mask, -1)
    documents, valid, held, blocks, images, *beside = whole_beside(masking.query, (
        masking.documents, masking.valid, held, groups.block_groups, groups.image_groups, *beside))
    seen = visibility_mask(masking.query.shape[1], masking.key.shape[-3], masking.causal, masking.window,
                           mask, documents, block_groups=blocks, image_groups=images, key_valid=valid,
                           key_runs=masking.runs, places=held, query_slots=masking.query_slots)
    return seen, documents, beside


def _masked(masking: _Masking, key: jax.Array, value: jax.Array, key_places: jax.Array, mask: jax.Array,
            implementation: AttentionImpl) -> _Masking:
    """`masking` reading `key` and `value` (at `key_places`) under the pairwise `mask` alone."""
    return masking._replace(
        key=key, value=value, key_places=key_places, causal=False, window=None, mask=mask, documents=None,
        max_segments=None, valid=None, runs=None, groups=type(masking.groups)(), query_places=None,
        query_slots=None, implementation=implementation)
