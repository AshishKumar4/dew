"""Which cache a server's rows draw over (`dew.inference.serving.Server.from_task`'s `cache`): whole rows
(`DenseKV`) or a pool of pages (`PagedKV`), the page policy a server takes where its caller names none
(`SHARED_PAGES_FROM`, `PAGE_SIZE`), what of it a model can serve (`unserved_modes`), and the rows it lays
(`served_rows`)."""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew._files import is_uri
from dew.batch import Variables
from dew.inference.pages import Pages
from dew.inference.prefix_store import PrefixStore
from dew.inference.serving_rows import DenseRows, PagedRows, Rows
from dew.inference.tasks import TextGeneration, cache_sized
from dew.lora import adapter_names
from dew.nn.kv_cache import KVCache, is_paged, unpaged
from dew.nn.protocols import Layered, Serving, cache_ceiling
from dew.nn.sharding import whole
from dew.sampling.strategies import Sample, Speculative, Strategy, opening_acceptance
from dew.sampling.text import chained_depths, empty_cache, rebuild_position


def unserved_modes(model: nn.Module, *, paged: bool = False, chunked: bool = False,
                   prefix: bool = False) -> str | None:
    """Why the serving modes asked would change what `model` computes, None where none would: a prompt
    prefilled in pieces or after a reused prefix where the model takes each prompt whole
    (`Serving.split_prefill_refusal`), and a paged cache where LongRoPE rebuilds a crossing request's
    (`rebuild_position`). A mixed admitting step it takes only where the model's own mixed refusal says
    none (`mixed_refusal`, LongRoPE's among them). The one owner of that policy, which a refusal and a
    default read."""
    whole = model.split_prefill_refusal() if isinstance(model, Serving) else None
    split = [name for name, active in (('chunked prefill', chunked), ('prefix reuse', prefix)) if active]
    if whole is not None and split:
        return f'{" and ".join(split)} would change what this model computes: {whole}'
    position = rebuild_position(model)
    if position is not None and paged:
        return (f'LongRoPE crossing position {position} cannot rebuild paged serving; use whole-prompt '
                'dense admission')
    return None


PAGE_SIZE = 64
"""The slots a page holds where a server's requests share prompts and neither its caller nor the model's
layout names a page size (`Server.from_task`'s 'shared'): for a served GRPO batch of a few prompts by
several samples each, pages of 64 were faster than pages of 16, and over long shared prompts faster than a
dense cache. Over short prompts no two of which share, pages drew fewer output tokens a second than whole
rows; a server pages by itself from `SHARED_PAGES_FROM`, or where its caller or the model's layout says so."""


@dataclass(frozen=True)
class DenseKV:
    """A server's cache each row holds whole, unpaged (`Server.from_task`'s `cache`): the model's own
    layout unpaged, its format and its offload, or the `layout` named, exactly."""

    layout: KVCache | None = None
    """The rows' layout (`dew.nn.kv_cache.KVCache`) as it states it, its format among it (`quantized`, None
    unquantized) and its offload; None, the model's own unpaged."""

    def __post_init__(self) -> None:
        if self.layout is not None and self.layout.page_size is not None:
            raise ValueError("a dense cache holds each row whole; its layout names no page_size "
                             "(PagedKV pages one)")


@dataclass(frozen=True)
class PagedKV:
    """A server's cache in a pool of pages every row draws from (`Server.from_task`'s `cache`), so short
    requests fit more rows than `pages * page_size / capacity`, and what the server keeps of the prompts'
    prefixes it computed: a prefix cache (`prefix_cache`), the states a row keeps beside its pages at its
    prefixes (`prefix_states`, `prefix_state_every`), the pages a host tier holds (`host_pages`) and those
    kept on disk (`prefix_store`, `store_bytes`), a paged cache's alone."""

    page_size: int | None = None
    """The slots a page holds over the model's own layout; None, its own layout's, else `PAGE_SIZE`."""
    pages: int | None = None
    """The pool's pages over the model's own layout; None, a row's whole capacity of pages for every slot, or
    where the devices have no room for so many beside the weights, two thirds of what they have as the server
    opens (`dew.inference.serving_room.pages_held`). A server holds its pool whole for as long as it lives; a
    row whose draws reach a page it has none left of preempts the one seated last. Name them where something
    else is to use the devices beside the server, such as a trainer's steps, or its host's memory, such as
    other processes that each serve alone there, which no server sees."""
    layout: KVCache | None = None
    """The pool's layout (`dew.nn.kv_cache.KVCache`) as it states it in place of the model's: its format
    (`quantized`, None unquantized), its offload, its page size (None, `PAGE_SIZE`) and its pool; None, the
    model's own, paged at `page_size`."""
    prefix_cache: bool | None = None
    """Whether a request reuses the pages of a prompt prefix an earlier request computed, its prompt's or
    the whole history a finished one drew (`PagedRows.finished`); None, wherever the server can reuse a
    prefix (`_reuses_prefixes`)."""
    prefix_states: int | None = None
    """The states a group keeps at its prompts' prefixes where the model keeps a row's state beside its
    pages (`dew.inference.pages.States`); None, one a slot."""
    prefix_state_every: int | None = None
    """The pages between the states kept below a prompt's deepest shareable page boundary, beside the one
    where it parts from the prompts before it (`Pages.parting`); None, that one alone."""
    host_pages: int = 0
    """The prefix pages a host tier holds, split over the groups (`dew.inference.pages`): copied there behind
    the steps as the pool reclaims them, the next to be reclaimed along with one that is, and back ahead of
    the seat of a waiting request that shares them."""
    prefix_store: str | os.PathLike[str] | None = None
    """A local directory the prefix cache keeps pages in past the host's memory and the server's life
    (`dew.inference.prefix_store.PrefixStore`): each one a second request reads, or the device reclaims, is
    written behind the steps, and a later request, of this server or the next over the same model and
    weights, reads it back before it is seated. None keeps none."""
    store_bytes: int | None = None
    """The bytes `prefix_store` holds at most, over every server that shares it, the least recently read
    giving way: the least that any of the servers sharing it at the time names; None, what its disk holds."""
    session_ttl: float | None = None
    """The seconds a session (`Server.submit`'s `session_id`) goes with no request running or waiting before
    the server closes it as `Server.close_session` does, so one its caller never closes holds its pages no
    longer; a request that comes after opens it anew. None, until it is closed."""
    shared: bool = False
    """Pages only where they pay (`_pages_pay`): where a server over them keeps a prefix cache, its caller's
    requests repeating prompts (a group's samples of one, a session's turns), the model's longest cache
    (`cache_ceiling`) holds a row in whole pages (`_holds`), and, where the server chooses pages over whole
    rows, its rows are at least the measured crossover's capacity (`SHARED_PAGES_FROM`): a stated
    `prefix_cache` or `host_pages`, or pages a layout declares, hold at any capacity (`_measured`, row
    13278); the model's own layout elsewhere (rows 5374, 5375, 7420, `PAGE_SIZE`). A pool of named `pages` is
    laid whether they pay or not, or refused where the model takes none."""

    def __post_init__(self) -> None:
        if self.layout is not None and (self.page_size is not None or self.pages is not None):
            raise ValueError("a paged cache's layout states its page_size and pages; name them on it, or "
                             "name them here over the model's own layout")
        if self.shared and self.prefix_cache is False:
            raise ValueError("shared pages are laid where a prefix cache over them pays; a cache that keeps "
                             "no prefix cache shares nothing: name its page_size without shared")
        for name in ("page_size", "pages", "prefix_states", "prefix_state_every"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if type(self.host_pages) is not int or self.host_pages < 0:
            raise ValueError(f"host_pages must be a non-negative integer, got {self.host_pages!r}")
        if self.session_ttl is not None and not 0 < self.session_ttl < math.inf:
            raise ValueError(f"session_ttl must be a positive number of seconds, got {self.session_ttl!r}")
        if self.store_bytes is not None:
            if type(self.store_bytes) is not int or self.store_bytes < 1:
                raise ValueError(f"store_bytes must be a positive integer, got {self.store_bytes!r}")
            if self.prefix_store is None:
                raise ValueError("store_bytes bounds the prefix_store a cache names, and this one names none")
        if self.prefix_store is not None and is_uri(os.fspath(self.prefix_store)):
            raise ValueError("prefix_store is a directory of a mounted disk, read as a request waits for its "
                             f"seat; got {os.fspath(self.prefix_store)}")

    @property
    def whole_unless_paying(self) -> bool:
        """Whether a server holds its rows whole over this cache where its pages do not pay: `shared` ones, in
        a pool the caller names no size of."""
        return self.shared and self.pages is None

    def check_repeatable(self) -> None:
        """Refuse a cache whose prompts read what earlier runs left to a server whose batches repeat
        (`Server.from_task`'s `repeatable`, `EpisodeCollector.repeatable`)."""
        if self.prefix_store is not None:
            raise ValueError("prefix_store serves a prompt the pages earlier runs left, which changes the "
                             "bits of its likelihoods from run to run: set repeatable=False to use the store")


type ServedCache = DenseKV | PagedKV
"""How a server lays its rows' cache (`Server.from_task`'s `cache`)."""


type PageSize = int | Literal["whole", "shared"] | None
"""A page size a run names for its served rollout's cache (`dew.config.lm.ServedRollout.page_size`): pages
of that many slots, each row's cache whole ('whole'), or pages where requests repeat prompts ('shared',
and None); `named_cache` reads it."""


def named_cache(page_size: PageSize, pages: int | None = None) -> ServedCache:
    """The cache a run's named `page_size` serves its rollouts over: whole rows for 'whole', pages of that
    many slots for an int, and pages where requests repeat prompts otherwise (`PagedKV.shared`), in a pool of
    `pages` where it names them (`PagedKV.pages`)."""
    if page_size == "whole":
        if pages is not None:
            raise ValueError(f"rows held whole take no pool of pages; name pages ({pages}) with a page_size "
                             "of slots or 'shared'")
        return DenseKV()
    return (PagedKV(shared=True, pages=pages) if page_size in (None, "shared")
            else PagedKV(page_size=page_size, pages=pages))


def served_layout(task: TextGeneration, capacity: int, cache: ServedCache | None = None) -> KVCache | None:
    """The cache layout `Server.from_task` lays `task`'s rows of `capacity` slots in for its `cache`
    (`_laid`), None for a model of no layout, whose rows are whole; and for pages where they pay
    (`PagedKV.shared`), that layout only where they pay (`_pages_pay`), None where not:
    what a caller serving the task only where its server shares prompts' pages reads, as an episode cohort
    does (`dew.objectives.rl.RolloutScheduler.episodes`)."""
    *_, strategy = task.controls().components()
    layout = _laid(task, cache, capacity, strategy)
    own = task.model.kv_cache if isinstance(task.model, Layered) else None
    base = cache.layout if isinstance(cache, PagedKV) and cache.layout is not None else own
    shares = layout is not None and _pages_pay(task.model, layout, capacity, strategy,
                                               measured=_measured(cache, base))
    return None if isinstance(cache, PagedKV) and cache.whole_unless_paying and not shares else layout


def _reuses_prefixes(model: nn.Module, kv_cache: KVCache | None, strategy: Strategy) -> bool:
    """Whether a server keeps a prefix cache it was not told to keep or not (`from_task`'s `prefix_cache`):
    where its layout pages (the model's own, or `kv_cache`), its rows draw a token or a speculative block a
    step, and serving it paged with a reused prefix computes what the model computes
    (`unserved_modes`)."""
    layout = kv_cache if kv_cache is not None else model.kv_cache if isinstance(model, Layered) else None
    return (layout is not None and layout.page_size is not None and isinstance(strategy, Sample | Speculative)
            and unserved_modes(model, paged=True, prefix=True) is None)


def _laid(task: TextGeneration, cache: ServedCache | None, capacity: int, strategy: Strategy,
          chunk: int | None = None) -> KVCache | None:
    """The layout a server lays its rows' cache in for `from_task`'s `cache`, None for a model of no
    layout, whose rows are whole: for None the model's own, its rows paged at `PAGE_SIZE` where it pages
    none and pages hold its rows (`_pages_itself`), each row taking its pages as it draws, so a short
    request holds a short row; for `DenseKV` the model's own unpaged, each
    row's cache whole; for `PagedKV` the model's own in pages of its `page_size` (the model's own, else
    `PAGE_SIZE`), its pool of `pages` (the model's own where its pages are the model's); and for
    `PagedKV.shared` over a model that pages none, those pages only where they pay (`_pages_pay`: a prefix
    cache kept, rows held in whole pages, at least the measured crossover's capacity; `pages` it names are
    laid whatever pays), so requests over one prompt prefill it once (rows 5374, 5375, 7420), the model's own
    unpaged elsewhere. A layout either names
    (`layout`) is laid in place of the model's, exactly: its format, its offload, a paged one's page size
    (`PAGE_SIZE` where it names none) and pool."""
    model = task.model
    own = model.kv_cache if isinstance(model, Layered) else None
    if cache is None:
        if own is None or own.page_size is not None:
            return own
        paged = dataclasses.replace(own, page_size=PAGE_SIZE, pages=None, groups=1)
        return paged if _pages_itself(task, paged, capacity, strategy) else own
    if isinstance(cache, DenseKV):
        laid = own if cache.layout is None else cache.layout
        return None if laid is None else unpaged(laid)
    if cache.layout is None:
        if own is None and cache.whole_unless_paying:
            return None
        base = KVCache() if own is None else own
        size = cache.page_size or base.page_size or PAGE_SIZE
        pages = cache.pages if cache.pages is not None else base.pages if size == base.page_size else None
    else:
        base = cache.layout
        size, pages = base.page_size or PAGE_SIZE, base.pages
    # Its pool split among the server's row groups where the server lays its rows (`_cache_rows`), not the
    # groups a saved model's layout was split among (the review of API02b: an odd pool named for one group
    # was refused as split among a saved model's two).
    paged = dataclasses.replace(base, page_size=size, pages=pages, groups=1)
    if not cache.whole_unless_paying or base.page_size is not None:
        return paged
    measured = _measured(cache, base, chunk)
    pays = _pages_pay(model, paged, capacity, strategy, measured=measured)
    return paged if pays else unpaged(base)


def _measured(cache: ServedCache | None, base: KVCache | None, chunk: int | None = None) -> bool:
    """Whether shared pages over `base` (`PagedKV.shared`) are chosen over whole rows by the measured
    crossover (`SHARED_PAGES_FROM`): where pages are the server's own choice, not a layout's (`base`'s own
    pages, the model's or the cache's) nor a requirement the caller states, a prefix cache it names
    (`prefix_cache`), pages it offloads (`host_pages`, `prefix_store`) or a prompt prefilled in pieces
    (`chunk`), which whole rows prefill only in a mixed admitting step a model may refuse: each holds at any
    capacity as before the crossover (rows 13278, 13539). One policy `_laid` and `served_layout` read."""
    stated = isinstance(cache, PagedKV) and (cache.prefix_cache is not None or cache.host_pages > 0
                                             or cache.prefix_store is not None)
    return not stated and chunk is None and (base is None or base.page_size is None)


SHARED_PAGES_FROM = 2048
"""The row capacity from which a server pages its rows by itself (`PagedKV.shared`), where neither its
caller (a stated prefix cache or host pages) nor the model's layout chooses pages (`_measured`): its
measured workload's crossover (row 7420). Groups of samples sharing a prompt ran slower paged than whole at
short prompts and faster from about this length; over prompts no two of which share, pages drew fewer
output tokens a second at short prompts and, at this length, more or fewer by device and slots. A heuristic
of that workload: matched sweeps by device, concurrency, context and sharing would place it better."""


def _pages_pay(model: nn.Module, paged: KVCache, capacity: int, strategy: Strategy, *,
               measured: bool = True) -> bool:
    """Whether shared pages (`PagedKV.shared`) pay over whole rows of `capacity` slots: a server over
    `paged` keeps a prefix cache (`_reuses_prefixes`), the model's longest cache (`cache_ceiling`) holds a
    row in whole pages (`_holds`), and, where `measured` (pages chosen over whole rows, not a model's own),
    the row is at least the measured crossover's (`SHARED_PAGES_FROM`)."""
    return ((not measured or (type(capacity) is int and capacity >= SHARED_PAGES_FROM))
            and _holds(model, capacity, paged.page_size)
            and _reuses_prefixes(model, paged, strategy))


def _holds(model: nn.Module, capacity: int, page_size: int | None) -> bool:
    """Whether `model`'s longest cache (`cache_ceiling`) holds a row of `capacity` slots in whole pages of
    `page_size` (`_rounded`), which `_served_layout` refuses where it does not."""
    ceiling = cache_ceiling(model)
    return (ceiling is not None and type(capacity) is int and capacity > 0
            and _rounded(capacity, ceiling, page_size) >= capacity)


def _pages_itself(task: TextGeneration, paged: KVCache, capacity: int, strategy: Strategy) -> bool:
    """Whether a server pages its rows itself over `paged`, its model's own layout in pages, where its caller
    names no cache (`_laid`): its rows draw a token or a speculative block a step, a paged
    cache computes what the model computes (`unserved_modes`), the model's longest cache holds a row in
    whole pages (`_holds`), the rows are at least the measured crossover's capacity (`SHARED_PAGES_FROM`,
    below which whole rows drew faster and held little), and the model keeps some leaf in pages
    (`_pages_some`)."""
    return (isinstance(strategy, Sample | Speculative) and type(capacity) is int
            and capacity >= SHARED_PAGES_FROM and unserved_modes(task.model, paged=True) is None
            and _holds(task.model, capacity, paged.page_size) and _pages_some(task, paged, capacity))


def _pages_some(task: TextGeneration, paged: KVCache, capacity: int) -> bool:
    """Whether `task`'s model over the paged layout `paged` keeps some leaf in a pool of pages (`is_paged`): a
    stack of recurrent mixers alone keeps each row's state, and no keys to page. Read off the shapes of one
    row's cache its holders open (`empty_cache`), which allocates nothing."""
    model, _, rounded = _served_layout(task.model, paged, capacity)
    sized = cache_sized(model, rounded)
    adapters = bool(adapter_names(sized))

    def opened(variables: Variables) -> Variables:
        return empty_cache(sized, variables, 1, 0, drafter=False,
                           adapters=jnp.full((1,), -1, jnp.int32) if adapters else None)

    with contextlib.nullcontext() if task.mesh is None else jax.set_mesh(task.mesh), whole():
        return is_paged(jax.eval_shape(opened, task.placed))


def _served_plan(strategy: Strategy) -> Speculative | None:
    """The speculative blocks a server's rows draw (`Dense.plan`), or None where they sample a token a step
    (`Sample`); a beam search refused by name. Speculative rows serve on a mesh as on one device: each block's
    device checks reach the next model call through a mixture's `shard_map` (jax-ml/jax#40907, fixed in the
    pinned jax)."""
    if not isinstance(strategy, Sample | Speculative):
        raise ValueError("a server runs the row-wise sampler or speculative blocks; a beam search is "
                         "batch-wide")
    return None if isinstance(strategy, Sample) else strategy


def _served_layout(model: nn.Module, kv_cache: KVCache | None,
                   capacity: int) -> tuple[nn.Module, KVCache, int]:
    """The served model over the layout `kv_cache` (`_laid`), the model's own where it is, its cache
    layout, and its rows' `capacity` rounded (`_rounded`), refused where the model's longest cache
    (`cache_ceiling`: the context its checkpoint states, past the cache it opens by default) holds it in no
    whole pages."""
    ceiling = cache_ceiling(model)
    if ceiling is None:
        raise ValueError("a server needs a model that declares its cache (max_seq_len)")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive number of cache slots per row")
    if kv_cache is not None and not (isinstance(model, Layered) and kv_cache == model.kv_cache):
        if not isinstance(model, Layered):
            raise ValueError(f"{type(model).__name__} declares no kv_cache layout to replace")
        model = model.with_kv_cache(kv_cache)
    if isinstance(model, Layered):
        # A row holds one request's tokens, one document (`KVCache.documents`).
        model = model.with_kv_cache(dataclasses.replace(model.kv_cache, documents=False))
    layout = model.kv_cache if isinstance(model, Layered) else KVCache()
    rounded = _rounded(capacity, ceiling, layout.page_size)
    if rounded < capacity:
        raise ValueError(f"a capacity of {capacity} passes the model's longest cache of {ceiling}"
                         + ("" if layout.page_size is None else f" in whole pages of {layout.page_size}"))
    return model, layout, rounded


def _rounded(capacity: int, ceiling: int, page_size: int | None) -> int:
    """A row's `capacity` slots rounded up to whole 64-slot tiles and whole pages of `page_size` within the
    model's longest cache `ceiling`, below `capacity` where the ceiling holds it in no whole pages: one
    program serves one capacity, so the cache holds whole tiles of it rather than a power-of-two bucket
    (every decode step's attention reads each slot, and a capacity of 384 bucketed to 512 read a third
    more), and a model shorter than the tiles keeps whole pages within its longest cache, which no row
    passes."""
    unit = math.lcm(64, page_size or 64)
    page = page_size or 1
    return min(-(-capacity // unit) * unit, ceiling // page * page)


def served_rows(task: TextGeneration, cache: ServedCache | None, strategy: Strategy, chunk: int | None,
                slots: int, capacity: int, groups: int, *, apart: bool = False,
                repeatable: bool = False) -> tuple[nn.Module, Rows, int]:
    """The task's model sized to the cache `Server.from_task` serves it over (`_laid`), the host side of
    its rows (`_cache_rows`) and the capacity rounded to whole tiles and pages: a paged cache's prefix cache
    as it names it, none where the server pages its rows itself, for their memory alone, a caller naming one
    where its requests share, and none in files where the server is `repeatable`
    (`PagedKV.check_repeatable`). Rows that prefill `apart`, on a mesh of their own, name no page another
    writes in the same step (`PagedRows.seat`)."""
    if repeatable and isinstance(cache, PagedKV):
        cache.check_repeatable()
    layout = _laid(task, cache, capacity, strategy, chunk)
    own = task.model.kv_cache if isinstance(task.model, Layered) else None
    kept = cache if isinstance(cache, PagedKV) else PagedKV(prefix_cache=False if layout != own else None)
    prefix_cache = (_reuses_prefixes(task.model, layout, strategy)
                    if kept.prefix_cache is None else kept.prefix_cache)
    if kept.session_ttl is not None and not prefix_cache:
        raise ValueError("session_ttl bounds how long a session holds a prefix cache's pages, and this "
                         "server keeps none; serve with cache=PagedKV(prefix_cache=True)")
    plan = _served_plan(strategy)
    if chunk is not None and (type(chunk) is not int or chunk < 1):
        raise ValueError("chunk must be a positive number of prompt tokens per piece")
    model, layout, rounded = _served_layout(task.model, layout, capacity)
    model, rows = _cache_rows(cache_sized(model, rounded), layout, slots, rounded, groups, chunk,
                              prefix_cache, kept.prefix_states, kept.prefix_state_every, kept.host_pages,
                              kept.prefix_store, kept.store_bytes,
                              lookahead=chained_depths(model, plan))
    if isinstance(rows, PagedRows):
        rows.apart, rows.sessions.ttl = apart, kept.session_ttl
    if plan is not None:
        # A block's rejected keys lie past its row's committed cursor, in its own pages as in its own row,
        # which its next block writes again (`staged_steps.committed`).
        # At depth one there is no candidate to test. The opening counts stay zero forever
        # (`_learned`), so even the step that chooses the cache layout needs just one token.
        opening = opening_acceptance(plan)
        width = 1 if opening is not None and opening[2] == 1 else None
        rows.placement = dataclasses.replace(rows.placement, plan=plan, width=width)
    return model, rows, rounded


def _cache_rows(model: nn.Module, layout: KVCache, slots: int, capacity: int, groups: int, chunk: int | None,
                prefix_cache: bool, states: int | None, every: int | None,
                host: int = 0, stored: str | os.PathLike[str] | None = None, most_stored: int | None = None,
                *, lookahead: int = 0) -> tuple[nn.Module, Rows]:
    """The model over its cache's layout, its pages pooled for `slots` rows of `capacity` slots in `groups`
    where it pages, and the rows' host side (`Server.from_task`'s arguments, `lookahead` the tokens past
    a page its keys depend on, `Pages.lookahead`). A pool holds the pages its layout names, or every
    row's capacity up to what the devices have room for (`Programs.fitted`)."""
    if (host or stored is not None) and not prefix_cache:
        raise ValueError(f"a {'host tier' if host else 'prefix store'} keeps a prefix cache's pages; serve "
                         "with cache=PagedKV(prefix_cache=True)")
    if host % groups:
        raise ValueError(f"host_pages ({host}) split over the {groups} groups the mesh splits rows into")
    if layout.page_size is None:
        if prefix_cache:
            raise ValueError("prefix caching runs over a paged cache; serve with cache=PagedKV()")
        return model, DenseRows(groups, chunk)
    width, rows = capacity // layout.page_size, slots // groups
    # Each group's part: its rows' every page, or its share of those named.
    part = rows * width if layout.pages is None else layout.pages // groups
    if layout.pages is not None and (not part or layout.pages != part * groups):
        raise ValueError(f"pages ({layout.pages}) split over the {groups} groups the mesh splits rows into, "
                         "each holding one at least")
    # The host holds the pages waiting to be written: at most those of two calls that read them out
    # (`serving_moves.Places.move`), one being written as the next comes.
    store = None if stored is None else PrefixStore(stored, most_stored, room=2 * groups * width)
    pages = [Pages(part, layout.page_size, prefix_cache=prefix_cache, host=host // groups,
                   lookahead=lookahead, store=store)
             for _ in range(groups)]
    # Only a model that declares its layout has a paged one; the default pages nothing. Each part lays its
    # pages and the null page every unassigned table entry names (`Pages.pool`).
    assert isinstance(model, Layered)
    model = model.with_kv_cache(dataclasses.replace(layout, pages=pages[0].pool * groups, groups=groups))
    return model, PagedRows(pages, chunk, width,
                            states=rows if states is None else states, every=every,
                            named=layout.pages is not None)
