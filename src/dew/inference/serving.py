"""Continuous batching for text: a slot scheduler over one resident KV cache.

`TextGeneration` runs a batch as one program, so its rows share a prompt
width and a budget and nothing joins until it returns. `Server` keeps the
cache instead: `slots` rows of `capacity` cache slots, refilled from a queue.
One jitted step per iteration prefills the prompts admitted this iteration
into their rows and draws one token for every occupied row, or, where the
task speculates (`Speculative`), drafts, verifies and emits a block in every
occupied row, its prompts prefilled apart; a row leaves on EOS or at its
budget, and its slot takes the next request. Each row carries
its own cursor, length and budget, and the attention mask hides free rows
and bucket filler.

The model's attention indexes its cache by batch row (`open_kv_cache` writes
`cache[row, cursor]`). Where the model says its layers run it
(`dew.nn.protocols.Serving`), over a dense cache or one page pool, an
admitting step is one forward over every token it runs: each row's last draw
and the admitted prompts, laid out in one row (`dew.nn.inputs.Admitted`), so
the projections read their weights once.
Otherwise (`Server.mixed_refusal` says why) the prompts run as one forward at
their own width and the decode trip as another, in one program. The prompts
are the fewest power-of-two rows that hold them (`admission_share`) at a
`SHAPE_BUCKETS` width capped at the capacity, so a server compiles one
program per prompt bucket plus the decode-only one.

`Server.from_task(task, slots=, capacity=)` builds it, so `dew.pipeline`
stays the one way to load weights and a processor, and every request runs
the task's bound policy. A request draws with its submitted key folded as a
one-row `TextGeneration` call folds it, so it draws the same tokens served
or alone, except where the model's products round at boundaries that its
programs' own roundings cross (a quantized decoder's moving weights, ledger
2032, and a paged prefill's attention where a device's paged kernel reads the
pool, docs/concepts/inference.md): there each draw is on par with the model's
full forward, by check 1, not equal to the lone task's. `submit` returns a
future for its `Generation`, `step` runs one iteration, `run` steps until
queue and rows are empty, and calling the server with a batch does both.

Per step the host does the admission bookkeeping and one copy of the drawn
ids, and reads a step's draws only after dispatching the next, so the device
never waits for it; a row's exit reaches the host a step late, and its slot
is refilled the step after. Submitting a request with an integer seed
launches nothing on the device: the admission's program makes its key.

Over a paged cache (`cache=PagedKV(...)`, its pages wherever they serve
requests that repeat prompts under `shared`, `Server.from_task`, and a
server's own choice where its caller names none and its rows are long)
the rows share one page pool whose ledger is `dew.inference.pages.Pages`, and a prompt runs over
the pool through its row's page table from the row's cursor. A row takes its
pages as its draws reach them, as vLLM's blocks are taken, and a pool whose
caller names no size starts small and doubles as its rows' pages need, so a
short request holds a short row; a pool at its most preempts the row seated
last, which prefills its prompt and draws again and draws on from them. A
decoding step reads its rows to the power of two their slots reach
(`Dense.reach`), so a short context reads, scores and attends that much of
the cache. A prompt can
then prefill in pieces while the other rows draw (`chunk`, which a dense
cache takes too where the step is mixed), and start from the pages of a
prefix an earlier request wrote (`prefix_cache`). A grammar
policy carries each row's automaton beside its cache. `DenseRows` and
`PagedRows` are the host sides of a cache, `Dense` and `Paged` the step's
admission.

This module is the host's scheduler. The device records and the programs it
feeds live in `dew.inference.serving_kernel`, and the packing of the weights
a decode step reads in `dew.nn.projections`.

On a mesh the server runs one program over every device, its state placed
by the weights' rule table (`dew.mesh.DEFAULT_RULES`). The slots split
as a batch's rows do (`activation_batch`), so each group of devices holds its
own rows and their cache or page share, draws for them, and seats requests
it has room for. Tensor parallelism splits the heads, mlp and vocabulary
within a group, and every write of a row's state is mapped over the groups,
so none of it crosses a group.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import itertools
import logging
import math
import threading
import time
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.experimental import checkify
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.typing import ArrayLike

from dew import _cache
from dew._coordination import agreed_reads
from dew._hashing import array_fingerprint
from dew._records import JSON
from dew.batch import COORDINATES_FIELD, POSITIONS_FIELD, VALIDITY_FIELD, Variables
from dew.collective import collective_host, pinned_get
from dew.inference.engine import (
    Timed,
    Waiting,
    checked,
    compiled_behind,
    laid_formats,
    normalized,
    reloaded,
    settled,
)
from dew.inference.pages import Pages, laid
from dew.inference.serving_kernel import (
    Admission,
    Bindings,
    Dense,
    Dispatched,
    Draws,
    Formats,
    Placement,
    Slots,
    StateTypes,
    Step,
    admitted_types,
    compiled_for,
    contiguous_paths,
    decode_programs,
    entry_programs,
    entry_shapes,
    grown_program,
    joined,
    mixed_refusal,
    opened,
    opened_in,
    page_programs,
    page_shapes,
    parameter_formats,
    prefill_program,
    prefilling,
    resident_formats,
    row_state,
    split_donated,
    state_programs,
    state_shapes,
    state_shardings,
    table_program,
)
from dew.inference.serving_rows import DenseRows, PagedRows, Row, Rows, call_writes
from dew.inference.tasks import (
    Processor,
    TextGeneration,
    cache_sized,
    generation_budget,
    prepared_inputs,
    shape_bucket,
)
from dew.layout import laid_coordinates, token_positions, token_validity
from dew.lora import adapter_names
from dew.mesh import batch_axes
from dew.nn.backbones.layer_names import restaged, stacked_by_stage, stage_count, stored_layers
from dew.nn.cross_attention import CrossBlocks
from dew.nn.inputs import (
    CONTEXT,
    CONTEXT_LENGTHS,
    CrossContext,
    ModelInputs,
    default_placement,
    host_token_rows,
    mesh_of,
    request_key,
)
from dew.nn.kernels import generation
from dew.nn.kernels.options import (
    Fetched,
    OuterProgram,
    compiler_options,
    program as outer_program,
    shapes_of,
)
from dew.nn.kv_cache import (
    GROUPS,
    ROUNDING_KEYS,
    SLOT_LEAVES,
    KVCache,
    is_paged,
    leaf_name,
    row_axis,
    unpaged,
)
from dew.nn.numerics import Numerics
from dew.nn.progress import END, Progress
from dew.nn.projections import pack_projections, packed_layout
from dew.nn.protocols import (
    CrossAttending,
    Layered,
    Looped,
    ProjectionGroup,
    Serving,
    StagedStacks,
    cache_ceiling,
)
from dew.nn.scatter import DROPPED
from dew.nn.sharding import FORWARD, held_by_stage, placing, whole
from dew.nn.visibility import with_served_blocks
from dew.sampling.decoding import Finishing, LogitsTransform, StopStrings
from dew.sampling.guided import Grammar
from dew.sampling.strategies import Sample, Speculative, Strategy
from dew.sampling.text import (
    Generation,
    Sampling,
    check_inputs,
    decoded_rows,
    empty_cache,
    passes_floor,
    rebuild_position,
    refuse_closed_holes,
)

Prompt = str | Sequence[int] | ArrayLike | ModelInputs
"""One request: text for the processor, one row of token ids, or one prepared row."""


def row_groups(mesh: Mesh | None) -> int:
    """How many groups of rows a server over `mesh` keeps, one per share of the slots."""
    return 1 if mesh is None else math.prod(mesh.shape[axis] for axis in batch_axes(mesh))


_log = logging.getLogger(__name__)


def admission_share(waiting: int, share: int) -> int:
    """The rows a group's share of an admitting step is padded to: the
    smallest power of two that holds `waiting` pieces, at most `share`.

    The admitting program prefills every row it is given, so padding one
    arriving prompt to the whole admission prefilled eight. Each width is its
    own compiled program, one per power of two. Serving Qwen3-0.6B on an RTX
    4080 to requests arriving as a Poisson process, 32 slots at 32 a second
    went from 3216 to 3832 tokens a second, TTFT p50 536 to 15.5 ms and the
    p99 token gap 30.2 to 11.2 ms; 128 slots at 56 a second from 5320 to 7064,
    2217 to 34.6 ms and 83.5 to 23.4 ms. A narrower prefill's GEMMs run at
    other shapes, so its bits can differ from the padded one's, within
    tests/reference_error.py's bound (docs/performance.md).
    """
    return min(share, 1 << max(waiting - 1, 0).bit_length())


class Ticket(Timed):
    """A submitted request's future `Generation`, with when it was
    submitted, admitted to a slot, when its first token reached the host
    and when it finished, in `time.perf_counter` seconds; `admitted`,
    `first` and `finished` are None until they happen. `first` less
    `submitted` is the time to first token.

    `tokens` are the ids the request has drawn so far, replaced whole each
    time the server reads a step's draws back, so a caller streams the
    request from them; the last value is the generation's own, and it is
    set before the result.

    A request is withdrawn by `Server.cancel`: one waiting in the queue
    (cancelled, `cancel`) is dropped when the server would seat it, and one
    seated is retired at the server's next step, its slots drawing nothing
    more and its pages back, its ticket settled with `CancelledError`."""

    def __init__(self) -> None:
        super().__init__()
        self.first: float | None = None
        self.tokens: tuple[int, ...] = ()
        self._token_callbacks: list[Callable[[Ticket], None]] = []

    def add_tokens_callback(self, callback: Callable[[Ticket], None]) -> None:
        """Call `callback(ticket)` on the serving thread after each read that
        adds to `tokens`. As with `add_done_callback`, an exception it raises
        is logged and the server goes on."""
        self._token_callbacks.append(callback)

    def _drew(self, tokens: Sequence[int]) -> None:
        self.tokens = tuple(tokens)
        for callback in self._token_callbacks:
            try:
                callback(self)
            except Exception as error:
                _log.error("exception calling a tokens callback for %r", self, exc_info=error)


@dataclass(frozen=True)
class _KeyData:
    """The shape and dtype of the data of a key of one implementation, and the key's own dtype."""

    shape: tuple[int, ...]
    dtype: np.dtype
    key_type: np.dtype


@functools.cache
def _key_data(impl: str) -> _KeyData:
    """A key of `impl`'s data's shape and dtype and its own dtype, read once, without a device."""
    key = jax.eval_shape(lambda: jax.random.key(0, impl=impl))
    bits = jax.eval_shape(lambda: jax.random.key_data(jax.random.key(0, impl=impl)))
    return _KeyData(bits.shape, bits.dtype, key.dtype)


def _seed(key: int | jax.Array, impl: str) -> int | jax.Array:
    """A request's key as a row holds it: an integer seed as given, for
    `_row_keys` to make into a key, or a key's data. `_row_keys` makes and
    reads every row's key with the server's PRNG implementation (`impl`), so
    a key of another is refused here, before the request queues."""
    if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        return int(key)
    typed = request_key(key)
    if typed.dtype != _key_data(impl).key_type:
        raise ValueError(f"a served request's key is {jax.random.key_impl(typed)}, and the server batches "
                         f"keys of the implementation that was the default as it was built, {impl}; pass an "
                         "integer seed or a key of that implementation")
    return jax.random.key_data(typed)


@functools.partial(outer_program, static_argnums=(5,))
def _row_keys(keys: tuple[jax.Array | np.ndarray, ...], seeds: jax.Array, seeded: jax.Array,
              folds: jax.Array, continuations: jax.Array, impl: str) -> jax.Array:
    """One fixed-width admission's key data, without a device-to-host read:
    each row's key, `key(seed)` where it came as an integer seed, folded by
    the row's index in the batch it came in, all of the server's PRNG
    implementation (`impl`, a static argument, as no trace context holds
    the default one). A key made here has the bits an eager
    `jax.random.key(seed)` has, so a request draws as it would alone, and
    submitting it launched nothing (each submit's own small programs left
    the RTX 4080 idle between serving steps). A row that is a request's
    continuation `c` past its first (`TextGeneration.n`) folds its key by
    `c` again, as `continuation_keys` folds a call's row's."""
    def folded(row: jax.Array, fold: jax.Array, continuation: jax.Array) -> jax.Array:
        key = jax.random.fold_in(jax.random.wrap_key_data(row, impl=impl), fold)
        again = jax.random.key_data(jax.random.fold_in(key, continuation))
        return jnp.where(continuation > 0, again, jax.random.key_data(key))

    made = jax.vmap(lambda seed: jax.random.key_data(jax.random.key(seed, impl=impl)))(seeds)
    return jax.vmap(folded)(jnp.where(seeded[:, None], made, jnp.stack(keys)), folds, continuations)


def _abstract(tree):
    """`tree` with each array its shape, dtype and placement alone (`jax.ShapeDtypeStruct`), its buffers freed
    where nothing else holds them (`Server.release`)."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(jnp.shape(leaf), jnp.result_type(leaf),
                                                          sharding=getattr(leaf, "sharding", None)), tree)




def _unserved_modes(model: nn.Module, *, paged: bool = False, chunked: bool = False,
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
    prefixes (`prefix_states`, `prefix_state_every`) and the pages a host tier holds (`host_pages`), a
    paged cache's alone."""

    page_size: int | None = None
    """The slots a page holds over the model's own layout; None, its own layout's, else `PAGE_SIZE`."""
    pages: int | None = None
    """The pool's pages over the model's own layout, a pool at its most from the first step; None, a pool
    that starts at every slot's `SHARED_PAGES_FROM` slots of pages and doubles as its rows' draws reach them,
    to a row's capacity of pages for every slot. Each size's programs compile behind the steps before the pool
    grows to it, or all before serving (`Server.prepare`); a row that needs its pages sooner preempts the one
    seated last, as in a pool at its most."""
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
    """The pages between the states kept below a prompt's deepest shareable page boundary."""
    host_pages: int = 0
    """The prefix pages a host tier holds beside the device's, split over the groups
    (`dew.inference.pages`)."""
    shared: bool = False
    """Pages only where they pay (`_pages_pay`): where a server over them keeps a prefix cache, its caller's
    requests repeating prompts (a group's samples of one, a session's turns), the model's longest cache
    (`cache_ceiling`) holds a row in whole pages (`_holds`), and, where the server chooses pages over whole
    rows, its rows are at least the measured crossover's capacity (`SHARED_PAGES_FROM`): a stated
    `prefix_cache` or `host_pages`, or pages a layout declares, hold at any capacity (`_measured`, row
    13278); the model's own layout elsewhere (rows 5374, 5375, 7420, `PAGE_SIZE`)."""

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


class PoolPrograms(NamedTuple):
    """What a server runs over its cache at one size of its pool (`Server._programs`)."""

    model: nn.Module
    """The model over the pool."""
    formats: Formats
    state: tuple[Slots, Slots]
    """The state's shapes in `formats`, as a step takes it (`state_shapes`)."""
    chosen: Step | None
    """The decoding step whose compile chose `formats`, where it takes the state as it leaves it
    (`resident_formats`): the step of no reach and no count of passes."""
    decoding: Step
    admitting: Step
    """The steps that compile one executable a placement and an admission's size (`Dispatched`)."""
    movers: dict[str, Callable]
    """The programs that move the state's pages, tables and row states (`Server._mover_programs`), where they
    are compiled ahead of the pool."""
    grown: dict[int, Callable]
    """The program that moves a smaller pool's state onto this one, by a group's pages of it."""

    def taken(self, placement: Placement, admission: Admission | None) -> Step:
        """The step a call of `placement` and `admission` runs."""
        if admission is not None:
            return self.admitting
        plain = not placement.counted and placement.reach is None
        return self.chosen if plain and self.chosen is not None else self.decoding


_POOLED_SERVERS = itertools.count()
"""The servers made over several processes, each made on every one, so its number is the same on each: what
names its stream of agreements (`agreeing_apart`)."""


type ServedCache = DenseKV | PagedKV
"""How a server lays its rows' cache (`Server.from_task`'s `cache`)."""

type PageSize = int | Literal["whole", "shared"] | None
"""A page size a run names for its served rollout's cache (`dew.config.lm.ServedRollout.page_size`): pages
of that many slots, each row's cache whole ('whole'), or pages where requests repeat prompts ('shared',
and None); `named_cache` reads it."""


def named_cache(page_size: PageSize) -> ServedCache:
    """The cache a run's named `page_size` serves its rollouts over: whole rows for 'whole', pages of that
    many slots for an int, and pages where requests repeat prompts otherwise (`PagedKV.shared`)."""
    if page_size == "whole":
        return DenseKV()
    return PagedKV(shared=True) if page_size in (None, "shared") else PagedKV(page_size=page_size)


def served_layout(task: TextGeneration, capacity: int, cache: ServedCache | None = None) -> KVCache | None:
    """The cache layout `Server.from_task` lays `task`'s rows of `capacity` slots in for its `cache`
    (`_laid`), None for a model of no layout, whose rows are whole; and for pages where they pay
    (`PagedKV.shared`), that layout only where they pay (`_pages_pay`), None where not:
    what a caller serving the task only where its server shares prompts' pages reads, as an episode cohort
    does (`dew.objectives.rl.RolloutScheduler.episodes`)."""
    *_, strategy = task.controls().components()
    layout = _laid(task, cache, capacity, strategy, None)
    own = task.model.kv_cache if isinstance(task.model, Layered) else None
    base = cache.layout if isinstance(cache, PagedKV) and cache.layout is not None else own
    shares = layout is not None and _pages_pay(task.model, layout, capacity, strategy, None,
                                               measured=_measured(cache, base))
    return None if isinstance(cache, PagedKV) and cache.shared and not shares else layout


class Server:
    """Serves text requests with continuous batching over one resident KV cache.

    A `TextGeneration` call runs its batch as one program, so no request can
    join until it returns. A server keeps `slots` rows of `capacity` cache
    slots each and refills them from a queue. Each step prefills the prompts
    admitted that step into free rows and draws one token for every occupied
    row, or a speculative block where the task speculates (`from_task`). A
    row leaves where the task's criteria end it (EOS, a stop string) or
    at its budget, and the next request takes its slot. Every request runs
    the task's policy and draws the same tokens it would draw through the
    task alone with the same key, except where the model's products round at
    boundaries that the two programs' roundings cross (the module docstring).

    Build one with `from_task`. `admission` bounds the prompts one step
    prefills. A request whose prompt and budget do not fit the capacity is
    refused at `submit`, with the error `TextGeneration` raises for a request
    over the model's context. Over a mesh, the slots and the admission split
    evenly over the groups of rows, and so do the pages of a paged pool. The
    server holds the weights its task's generations read (`TextGeneration.placed`,
    at their decoding storage, `dew.interop.weights.decoding_storage`), to which
    `reload` casts the weights it is handed.
    """

    def __init__(self, model: nn.Module, variables: Variables, processor: Processor | None, *,
                 sampling: Sampling, transforms: tuple[LogitsTransform, ...], stopping: Finishing,
                 grammar: Grammar | None, rows: Rows, slots: int, capacity: int, admission: int,
                 default_budget: int | None, max_length: int | None, decode_steps: int,
                 prefix: int | Literal["prompt"] | None = None, precision: Numerics | None = None,
                 progress: Progress = END, prefill_mesh: Mesh | None = None, n: int = 1) -> None:
        if type(slots) is not int or slots < 1:
            raise ValueError("slots must be a positive number of resident rows")
        # The continuations a request draws (`TextGeneration.n`), each a row of its own.
        self.n = _counted(n)
        # The serving modes that would change what the model computes are refused.
        if (unserved := _unserved_modes(
                model, paged=isinstance(rows, PagedRows), chunked=rows.chunk is not None,
                prefix=isinstance(rows, PagedRows) and any(part.prefix_cache for part in rows.pages))):
            raise ValueError(unserved)
        if type(decode_steps) is not int or decode_steps < 1:
            raise ValueError("decode_steps must be a positive number of iterations per device call")
        self.mesh = mesh_of(variables)
        self.groups = row_groups(self.mesh)
        if slots % self.groups or admission % self.groups:
            raise ValueError(f"slots ({slots}) and admission ({admission}) must divide by the "
                             f"{self.groups} groups the mesh splits rows into")
        if type(admission) is not int or not 1 <= admission <= slots:
            raise ValueError("admission must be between one and the slot count")
        self.model = model
        self.cross: tuple[CrossBlocks, int, np.dtype] | None = None
        """The model's cross-attention layers and its context's width and dtype, where a request may
        carry a context beside its prompt."""
        if isinstance(model, CrossAttending) and model.cross_attention is not None:
            self.cross = (model.cross_attention, model.context_width, np.dtype(model.context_dtype))
        self.variables = variables
        self._weight_groups: list[ProjectionGroup] = []
        self.processor = processor
        if sampling.stop and not any(isinstance(criterion, StopStrings) for criterion in stopping.ending):
            raise ValueError("a server takes stop strings compiled into stopping; build it with "
                             "Server.from_task, which compiles the task's")
        self.pad_id = sampling.pad
        self.sampling = dataclasses.replace(sampling, pad_token_id=self.pad_id)
        self.transforms = transforms
        self.stopping = stopping
        self.slots, self.capacity, self.admission = slots, capacity, admission
        self.default_budget = default_budget
        self.max_length = max_length
        self.prefix: int | Literal["prompt"] | None = prefix
        # The numerics its task's run trained in (`InItsForm`), which every step traces under; None,
        # those in effect around it.
        self.precision = precision
        # The run's progress a model that reads one draws at (`dew.nn.progress`), an input of every step
        # like the weights, which `reload` moves to each version it serves without a compile.
        self.progress = progress
        # Its rows' keys' PRNG implementation, and the trace states it was made under (`_context`).
        self.decode_steps, self.steps, self.prng, self._made_under = (decode_steps, 0, rows.placement.prng,
                                                                      _cache.carried())
        self._waiting: Waiting[Row] = Waiting("the server stopped after a device check failed")
        """The requests waiting for a slot."""
        self.arrived: Callable[[], None] = _nothing
        self.admitting: Callable[[], contextlib.AbstractContextManager[None]] = contextlib.nullcontext
        self._rows: dict[int, Row] = {}
        self._pending: tuple[checkify.Error, Draws] | None = None
        self.rows = rows
        self.grammar = grammar
        self.prefix_hits = 0
        """The number of prompt tokens served from shared prefix pages instead of prefilled."""
        self.preempted = 0
        """The rows a pool at its most pages preempted so a row seated before them drew on (`_grown`), each
        prefilled again with its draws and drawing on from them."""
        self._seats = 0
        """Rows seated so far, each row's place among them its `Row.seat`."""
        self._admitted = (
            None if self.mesh is None else NamedSharding(self.mesh, P(batch_axes(self.mesh) or None))
        )
        self._local = _local_groups(self._admitted, slots, self.groups)
        """The groups of slots on this process's devices, which it seats and reads: every group on one
        process; on a mesh over several, each process its own, and every step agreed among them
        (`_agreed`)."""
        self.pooled = self._admitted is not None and not self._admitted.is_fully_addressable
        """Whether the server's mesh spans several processes, which step it together (`run`, `step`); an
        `Engine` steps a server of one process."""

        self._prefill_apart(prefill_mesh)
        with self._context():
            self._hold_layout(model, variables)
            # The free slots' types beside their cache: an admission's prefill's (`_admitted_types`).
            shapes = jax.eval_shape(functools.partial(
                opened, model, pad_id=self.pad_id, slots=slots, capacity=capacity, plan=rows.placement.plan,
                impl=self.prng, types=(types := self._admitted_types())), variables)
            rows.check(shapes.decoder.cache)
            self._read_leaves(rows, shapes.decoder.cache)
            # None selects the one mixed forward of `_mixed_step`.
            self.mixed_refusal = ("its prompts prefill on a mesh of their own" if prefill_mesh is not None
                                  else mixed_refusal(model, shapes, rows.placement))
            """Why the admitting step prefills in a separate forward, or None when it runs one mixed forward.

            The mixed forward covers each row's last draw and the admitted
            prompts in one pass, so the projections read their weights once.
            """
            if self.mixed_refusal is None:
                rows.placement = dataclasses.replace(rows.placement, mixed=True)
            elif isinstance(rows, DenseRows) and rows.chunk is not None:
                raise ValueError(f"chunked prefill over a dense cache runs in the mixed admitting step, "
                                 f"which this model cannot take: {self.mixed_refusal}")
            else:
                _log.info("the admitting step prefills in a forward of its own: %s", self.mixed_refusal)
            self._lay_weights()
            self._types = types
            from dew.nn.kernels import tuning_run

            self._tuned_picks = generation.triton_runs() or tuning_run._on_its_tpu()
            self._over = self._programs(model, shapes)
            self._open()
            # Each run by its executable, as the steps are.
            self._movers: dict[str, Callable] = {
                name: Fetched(program) for name, program in self._mover_programs(self._over.formats).items()}
        self._ready: dict[int, PoolPrograms] = {}
        """What the server runs over each larger size of its pool, by a group's pages, compiled before the
        pool grows to it (`prepare`)."""
        self._ahead: tuple[int, threading.Thread, Future[PoolPrograms]] | None = None
        """The size compiling behind the steps, its thread and what it settles (`_compile_ahead`)."""
        self._agreed_ready = False
        """Whether every process held a larger pool's programs ready as the last step agreed
        (`_larger_ready`)."""
        self._extent = 0
        """The most slots a row held once the last call ran, on any process (`_seated`'s `reach`)."""
        self._stream = f"serving-pool-ahead/{next(_POOLED_SERVERS)}" if self.pooled else None
        """The stream its compiles behind the steps agree in, over several processes (`_compile_ahead`)."""
        self._calls: dict[Hashable, tuple[Placement, Admission | None]] = {}
        """Each kind of call the steps have made, its admission as shapes, which a larger pool's programs are
        compiled for."""

    def _lay_weights(self) -> None:
        """The weights in the layout the step reads them (`parameter_formats`), each written there once, and
        the order each projection reads its weight in (`contiguous_paths`); no step bound to them yet."""
        with held_by_stage(self._scanned[0]):
            self._weight_formats = parameter_formats(self.variables, self.slots // self.groups)
        if self._weight_formats is not None:
            self.variables = reloaded(self.variables, self.variables, borrowed=True,
                                      formats=self._weight_formats)
            self._weight_formats = laid_formats(self.variables, self._weight_formats)
        self._contiguous = contiguous_paths(self._weight_formats)
        self._bindings: Bindings = {}

    def _read_leaves(self, rows: Rows, cache: Variables) -> None:
        """What the server reads off its free slots' decode cache (`cache`, its types): the leaves a prompt's
        slot holds beside its tokens and whether its steps read to a reach."""
        held = {leaf_name(path) for path, _ in jax.tree_util.tree_leaves_with_path(cache)}
        self.group_fields = frozenset(name for name, leaf in GROUPS.items() if leaf in held)
        """The group fields some layer reads whole (`dew.nn.kv_cache.GROUPS`), whose groups its cache
        keeps beside the keys: the ones a served prompt's slot beside its tokens."""
        self.keyed = ROUNDING_KEYS in held
        """Whether a layer's decode cache holds its rows' rounding keys (`dew.nn.kv_cache.ROUNDING_KEYS`),
        so a prompt's state follows its request's key, which then names its prefix too (`_prepared`)."""
        self._reaches = isinstance(rows, PagedRows) or bool(held & SLOT_LEAVES)
        """Whether a decoding step reads less of the cache at a shorter reach (`Dense.reach`): a pool's
        rows through their tables' first pages, a dense row's slot leaves (a QSA layer's windows) at
        their first entries; a dense cache of keys alone reads each row to its cursor whatever its
        reach. A row drawing speculative blocks reaches the block its call writes (`written`)."""

    @property
    def written(self) -> int:
        """The slots a drawing row's call writes at most (`call_writes`), which its pages (`Row.due`) and its
        step's reach hold."""
        return call_writes(self.decode_steps, self.rows.placement.plan)

    def _programs(self, model: nn.Module, shapes: Slots) -> PoolPrograms:
        """The programs the server's steps run over a state of `shapes`, `model`'s: its layout-choosing decode
        step compiled (`resident_formats`), every other at its first call or before it (`_compiled_for`)."""
        offloaded = isinstance(model, Layered) and model.kv_cache.offloaded
        formats, chosen = resident_formats(
            model, self.variables, self.pad_id, self.rows.placement, self.decode_steps, shapes,
            state_shardings(self.mesh, shapes, offloaded=offloaded), self._admitted, self.transforms,
            self.stopping, self.grammar, self.progress, self.sampling.head, pooled=self.pooled,
            weights=self._weight_formats, bindings=self._bindings)
        step, admitting = (Dispatched(program, read_picks=self._tuned_picks, pooled=self.pooled,
                                      bindings=self._bindings, contiguous=self._contiguous)
                           for program in decode_programs(formats, self._admitted, compiler_options(),
                                                          weights=self._weight_formats))
        # The compile that chose the layout is the decoding step: compiling it again at the
        # formats would repeat the server's largest compile (`resident_formats`).
        return PoolPrograms(model, formats, state_shapes(shapes, formats), chosen, step, admitting, {}, {})

    def _shapes_over(self, model: nn.Module) -> Slots:
        """The shapes of the server's state over `model`'s cache (`opened`)."""
        return jax.eval_shape(functools.partial(
            opened, model, pad_id=self.pad_id, slots=self.slots, capacity=self.capacity,
            plan=self.rows.placement.plan, impl=self.prng, types=self._types), self.variables)

    def _hold_layout(self, model: nn.Module, variables: Variables) -> None:
        """The layout the served weights hold, which `reload` lays the weights it is handed out in: their
        projection groups held packed (`packed_layout`), the runs they hold stacked as their scan reads them
        (`resident`) with the collections holding them so, and each leaf's shape and dtype as its source
        reads it, on its stored layer (`stored_layers`): a reload's leaves are checked and cast a layer at a
        time, before their runs stack."""
        groups, source_shapes = packed_layout(model, variables)
        self._weight_groups.extend(groups)
        staged = tuple(name for name, tree in variables.items() if stacked_by_stage(tree))
        sites = (model.stage_sites(source_shapes, stage_count(source_shapes))
                 if staged and isinstance(model, StagedStacks) else ())
        self._scanned = (sites, staged, source_shapes)
        self._source_shapes = source_shapes
        self._layered_shapes = jax.eval_shape(functools.partial(stored_layers, model), source_shapes) if (
            staged) else source_shapes

    def _open(self) -> None:
        """Open the cache in the formats the step reads it in (`opened_in`), every slot free, and the store of
        row states beside it (`_keep_states`)."""
        self._resident, self._carried = split_donated(opened_in(self._over.formats)(
            self.model, self.variables, self.pad_id, self.slots, self.capacity, self.rows.placement.plan,
            self.prng, self._types))
        self._keep_states()
        self._released = False

    def release(self) -> None:
        """Free what the server holds on its devices between uses, as a rollout engine beside a trainer
        sleeps through the trainer's update (verl's vLLM `sleep`): its cache's pages and row states and its
        copy of the weights, each prefix page forgotten; what it planned and compiled it keeps. Refused while
        a request runs or waits on any process the server spans, every process taking the release together,
        and, as `reload`, not thread-safe against `step` or a request's admission,
        which the caller serializes it with. A released server admits no request until `reload` hands it
        weights, its cache opened anew: an episode collector's served cohorts, one server reloaded with each
        cohort's snapshot (`dew.objectives.rl.EpisodeCollector.cache`)."""
        # A server over several processes releases with no request on any of them, where one releasing
        # alone beside a process still holding one discarded the buffers their next step reads.
        if not self.idle():
            raise ValueError("a server releases its cache and weights with no request running or waiting on "
                             "any process it spans; settle them (run) first")
        # Each array's shape, dtype and placement alone: the weights' are what `reload` places the next
        # weights by.
        self._bindings.clear()
        self.variables = _abstract(self.variables)
        if self.prefill_mesh is not None:
            self._prefill_variables = _abstract(self._prefill_variables)
        self._resident, self._carried = _abstract(self._resident), _abstract(self._carried)
        self._states = self._host = self._host_states = None
        self.rows.reloaded()
        self._released = True

    def idle(self) -> bool:
        """Whether no request waits or runs, and no call's draws wait to be read (`busy`), on any process the
        server spans: on a mesh over several, every process asks together and hears every one's answer."""
        return not any(self._agreed("serving idle", lambda: self.busy, bool)[1])

    @property
    def released(self) -> bool:
        """Whether the server holds no cache and no weights (`release`) until `reload` hands it some."""
        return self._released

    def _prefill_apart(self, mesh: Mesh | None) -> None:
        """Prefill the admitted prompts on `mesh`, apart from the decoding mesh (`from_task`'s
        `prefill_mesh`): the program that runs there and a copy of the weights placed on it."""
        self.prefill_mesh = mesh
        if mesh is None:
            return
        spans = {device.process_index for device in mesh.devices.flat}
        if spans != ({jax.process_index()} if self.mesh is None else
                     {device.process_index for device in self.mesh.devices.flat}):
            # Each process's requests reach the prefill mesh through the server's own steps, which the
            # processes take together only where the server's mesh spans them all.
            raise ValueError("a server prefills on a mesh over the processes its own mesh spans; place its "
                             "weights over the same processes as prefill_mesh")
        rows = self.rows
        if not isinstance(rows, DenseRows) or rows.chunk is not None or rows.placement.plan is not None:
            raise ValueError("a server that prefills on a mesh of its own prefills each prompt whole over a "
                             "dense cache; serve it without page_size, chunk or a speculative plan")
        self._prefill = prefill_program()
        self._prefilled = prefilling(self._prefill)
        self._prefill_variables = _on_mesh(self.variables, mesh)

    def _keep_states(self) -> None:
        """Open the store of row states a shared prefix is read with, where the rows keep state beside
        their pages (`PagedRows.stateful`), and the host tiers' stores, every entry free: its slots and
        entries are padded to fixed sizes. The programs that move them are the server's
        (`_mover_programs`)."""
        self._states: Variables | None = None
        """Each row state leaf (`row_state`) with its slot axis holding the groups' `States` entries,
        placed as the slots are; None where rows keep none."""
        self._restores: list[tuple[int, int]] = []
        """The (slot, entry) pairs the next call restores before it runs: rows seated after a prefix, up
        to every slot, whether or not their first piece goes in that call."""
        self._captures: list[tuple[int, int]] = []
        self._dropped: Counter[Ticket] = Counter()
        """Each request cancelled while it waited whose continuations are not all dropped yet: how many are
        (`_seat`)."""
        self._gathering: dict[Ticket, dict[int, Generation[np.ndarray]]] = {}
        """Each request drawing several continuations whose rows are not all finished: their generations
        by continuation (`_finish`)."""
        """The (slot, entry) pairs whose state the last call left at a kept boundary."""
        self._finished: list[tuple[int, int]] = []
        """The (slot, entry) pairs keeping a finished row's state at its history's end (`PagedRows.finished`),
        which the next step keeps before anything reads or moves an entry: a continuation it seats restores
        that entry, so the capture comes first."""
        self._holding: set[int] = set()
        """The slots of finished rows whose state `_finished` keeps, seated again once it has."""
        self._retiring: set[int] = set()
        """The slots of rows withdrawn while they ran (`_retired`), seated again once the draws a call in
        flight made there are read (`_settle`), which the step retiring them does on either of its exits."""
        self._withdrawing: set[Ticket] = set()
        """The requests withdrawn while they ran (`cancel`), which the next step retires (`_retired`)."""
        self._withdrawal = threading.Lock()
        rows = self.rows
        if isinstance(rows, PagedRows) and rows.stateful:
            entries = rows.states * self.groups

            def store(path, leaf):
                # Each entry where a slot's row is: a run's bank holds its layers first (`row_axis`).
                axis = row_axis(path)
                return jax.device_put(jnp.zeros((*leaf.shape[:axis], entries, *leaf.shape[axis + 1:]),
                                                leaf.dtype), leaf.sharding) if row_state(path) else None

            self._states = jax.tree_util.tree_map_with_path(store, self.cache)
        self._state_shapes = None if self._states is None else shapes_of(self._states)
        """The store's shapes, which its programs are made and compiled for: a step donates the store itself,
        which a compile beside it could read as it goes."""
        self._host_states: dict[int, list[np.ndarray]] | None = None
        """The row state store's host tier: each of this process's host slots, by the slot's global index,
        its entry of each state leaf (`dew.inference.pages.States`); None without one."""
        states_host = (rows.pages[0].states.host.slots if isinstance(rows, PagedRows)
                       and rows.pages[0].states is not None else 0)
        if self._states is not None and states_host:
            self._host_states = {}
        self._host: dict[int, list[np.ndarray]] | None = None
        """The prefix cache's host tier: each of this process's host slots, by the slot's global index, its
        page of each pool leaf (`dew.inference.pages.Transfers`); None without one."""
        if isinstance(rows, PagedRows) and rows.pages[0].host:
            self._host = {}

    def _mover_programs(self, formats: Formats) -> dict[str, OuterProgram]:
        """The programs that move row states between the cache in `formats` and their store
        (`state_programs`), the store's entries and the pool's pages to and from the host (`entry_programs`,
        `page_programs`) and a drawing row's grown pages into its table (`table_program`), by name: made by
        the placements alone, which every opening of its cache (`_open`) keeps."""
        movers: dict[str, OuterProgram] = {}
        if not isinstance(self.rows, PagedRows):
            return movers
        part = self.rows.pages[0]
        if self._state_shapes is not None:
            movers["restored"], movers["captured"] = state_programs(formats, self._state_shapes)
            if part.states is not None and part.states.host.slots:
                movers["read_entries"], movers["written_entries"] = entry_programs(
                    self._state_shapes, self._admitted)
        if part.host:
            movers["read_pages"], movers["written_pages"] = page_programs(formats, self._admitted)
        movers["written_tables"] = table_program(formats, self._admitted, self.groups)
        return movers

    def _mover_calls(self, resident: Slots, carried: Slots) -> dict[str, tuple]:
        """What each of the programs that read or write the pool (`_mover_programs`) is called with, as
        shapes, over a state of `resident` and `carried`: each call pads its places to one size."""
        def places(*shape: int, placed: NamedSharding | None = None) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(shape, jnp.int32, sharding=placed)

        calls: dict[str, tuple] = {}
        if (states := self._state_shapes) is not None:
            calls["restored"] = (resident, carried, states, places(self.slots), places(self.slots))
            calls["captured"] = (states, resident, carried, places(self.admission), places(self.admission))
        assert isinstance(self.rows, PagedRows)
        if self.rows.pages[0].host:
            width = self.admission * self.rows.width
            share = width // self.groups
            held = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
                (self.groups, *leaf.shape), leaf.dtype, sharding=self._admitted),
                page_shapes(resident, carried, share))
            calls["read_pages"] = (resident, carried, places(width))
            calls["written_pages"] = (resident, carried, places(self.groups, share), held)
        grown = places(self.slots * self.rows.needed(self.written), placed=self._admitted)
        calls["written_tables"] = (resident, carried, grown, grown, grown)
        return calls

    def _compiled_for(self, over: PoolPrograms, calls: Iterable[tuple[Placement, Admission | None]]) -> None:
        """Compile `over`'s steps for `calls`, each a placement and its admission's shapes, before any
        runs."""
        for placement, admission in calls:
            step = over.taken(placement, admission)
            if isinstance(step, Dispatched):
                step.prepared(over.model, shapes_of(self.variables), self.pad_id, placement,
                              self.decode_steps, *over.state, admission, self.transforms, self.stopping,
                              self.grammar, self.progress, self.sampling.head)

    def _compiled_over(self, part: int, calls: Iterable[tuple[Placement, Admission | None]],
                       smaller: Mapping[int, PoolPrograms]) -> PoolPrograms:
        """What the server runs over a pool of `part` pages a group, compiled for `calls`, its movers and the
        move onto it from each of the `smaller` sizes, by a group's pages, so a pool that grows to it compiles
        nothing. It reads what the server's steps leave as it is, so it runs beside them."""
        assert isinstance(self.model, Layered)
        model = self.model.with_kv_cache(dataclasses.replace(
            self.model.kv_cache, pages=laid(part) * self.groups))
        over = self._programs(model, self._shapes_over(model))
        self._compiled_for(over, calls)
        self._compiled_movers(over)
        for count, held in smaller.items():
            over.grown[count] = self._move_onto(over, held)
        return over

    def _compiled_movers(self, over: PoolPrograms) -> None:
        """Compile the programs that read or write `over`'s pool (`_mover_calls`), before any runs."""
        made = self._mover_programs(over.formats)
        for name, arguments in self._mover_calls(*over.state).items():
            over.movers[name] = compiled_for(made[name], *arguments)

    def _move_onto(self, over: PoolPrograms, held: PoolPrograms) -> Callable:
        """The program that moves the state over `held`'s pool onto `over`'s larger one (`grown_program`),
        compiled: it takes the weights and the state."""
        return compiled_for(grown_program(over.formats), over.model, shapes_of(self.variables), self.pad_id,
                            self.slots, self.capacity, self.rows.placement.plan, self.prng, self._types,
                            self.groups, joined(*held.state))

    def prepare(self, prompts: Iterable[int] = ()) -> None:
        """Compile now what serving would compile as it met it: the decoding step at every reach its rows'
        slots take (`Dense.reach`), the admitting step for prompts of these token counts, `prompts`, at every
        number of them it seats a step, and both over every size the server's pool grows to
        (`PagedKV.pages`), with the moves between them. A served step of those then compiles nothing, however
        far its rows draw. A prompt carrying image or block groups, or a count of passes of its own, still
        compiles at its first step. A program a size: name the prompts' lengths that matter. Serialize it
        with `step`, as `reload` is; over several processes every process prepares alike."""
        base = self.rows.placement
        reaches: list[int] = []
        reach = self._reached(1)
        while reach is not None:
            reaches.append(reach)
            reach = self._reached(reach + 1)
        widths = sorted({width for length in prompts for width in self._widths(length)})
        share = self.admission // self.groups
        counts = sorted({admission_share(waiting, share) for waiting in range(1, share + 1)})
        # Built where a step builds its own, outside the context its programs trace in (`step`), so the
        # program that makes their rows' keys is the one a step runs.
        admissions = [self._admit([[] for _ in range(self.groups)], count, width, [])
                      for width in widths for count in counts]
        with self._context():
            calls = [(dataclasses.replace(base, reach=reach), None) for reach in (None, *reaches)]
            for admission in admissions:
                if self.prefill_mesh is not None:
                    assert admission is not None
                    admission = self._prefilled_elsewhere(admission, base)
                calls.append((base, shapes_of(admission)))
            self._compiled_for(self._over, calls)
            if not isinstance(self.rows, PagedRows):
                return
            self._compiled_movers(self._over)
            self._movers.update(self._over.movers)
            smaller = {self.rows.pages[0].count: self._over}
            while (part := self._wanted(1, held=max(smaller))) > max(smaller):
                if (over := self._ready.get(part)) is None:
                    over = self._ready[part] = self._compiled_over(part, calls, smaller)
                else:
                    self._compiled_for(over, calls)
                smaller[part] = over
            self._agreed_ready = bool(self._ready)

    def _widths(self, length: int) -> set[int]:
        """The widths the admitting steps of a prompt of `length` tokens take (`_admitted_width`): its whole's
        or its pieces', and where a request may share an earlier one's prefix, whatever is left of it."""
        chunk = self.rows.chunk
        longest = length if chunk is None else min(length, chunk)
        pieces = {longest, length if chunk is None else length % chunk or longest}
        if self.reuses_prefixes:
            pieces.update(range(1, longest + 1))
        return {self._admitted_width(piece) for piece in pieces if piece}

    @contextlib.contextmanager
    def _context(self) -> Iterator[None]:
        """The mesh the model traces under, so a layer that reads it, such as an expert exchange, finds it,
        and its projections' weights each whole on it (`placing`, `dew.nn.sharding.FORWARD`), so a
        projection mapped per shard takes a launch on each device's rows (off a mesh none, so its programs
        are its task's own calls'), under the numerics its task's run trained in, with its rows' PRNG
        implementation the default, so a key a layer draws (a stochastic rounding stream) is of the
        implementation its cache was opened with, whatever thread serves it, and the kernel choices it was
        made under (a banked stack's scan, `generation.chosen(layer_scan=...)`), which hold per thread. The
        model
        runs its stack and sequences whole (`whole`): on a mesh with a stage or sequence axis the training
        forward pipelines the stack or splits a sequence's positions, which one token a step leaves nothing
        to do."""
        with (self._made_under(), contextlib.nullcontext() if self.mesh is None else jax.set_mesh(self.mesh),
              whole(),
              placing(None if self.mesh is None else FORWARD),
              contextlib.nullcontext() if self.precision is None
              else generation.run_precision(self.precision),
              jax.default_prng_impl(self.prng)):
            yield

    @classmethod
    def from_task(cls, task: TextGeneration, *, slots: int, capacity: int,
                  admission: int | None = None, cache: ServedCache | None = None, chunk: int | None = None,
                  decode_steps: int = 1, prefill_mesh: Mesh | None = None) -> Server:
        """Build a server over the task's model, weights, processor and policy.

        `capacity` is rounded up to whole 64-slot tiles and whole pages, and
        must stay within the model's context. The task's `n` must be one, and
        its strategy the row-wise sampler, with or without a grammar, or
        speculative blocks (`Speculative`): each iteration then drafts,
        verifies and emits a block in every row, which draws as the row-wise
        sampler draws, over a dense cache whose prompts prefill whole.

        `cache` lays the rows' cache (`_laid`): whole rows (`DenseKV`), or a
        pool of pages every row draws from (`PagedKV`), so short requests fit
        more rows than `pages * page_size / capacity`, with what the server
        keeps of the prompts' prefixes; None keeps the model's own layout, its
        prefix cache kept wherever it pages and the server can reuse a prefix,
        and pages a model's rows of no pages of its own where rows of at least
        `SHARED_PAGES_FROM` slots sample a token a step, each row taking pages
        as its draws reach them, the pool growing as they do, and no prefix
        cache. A pool of pages a row's request outgrows preempts the row seated
        last, which runs again from its prompt and draws and draws on as it
        would have; a step reads its rows to the power of two their slots reach
        (`Dense.reach`).
        `chunk` prefills a prompt in pieces of at most that many tokens, one
        piece a step, so a long prompt does not stall the rows beside it. It
        also works over a dense cache where the admitting step is mixed.

        A paged cache's prefix cache (`PagedKV.prefix_cache`) lets a request
        reuse the pages of a prompt prefix an earlier request computed; by
        default it is kept wherever the layout pages and the server can reuse
        a prefix (the rows sample a token a step, prefill on the server's own
        mesh, and the model computes a prompt split as it computes it whole,
        `Serving.split_prefill_refusal`), a request drawing what it draws
        without it. Where the model keeps a row's own state beside its pages
        (a recurrent mixer's memory, latent attention's index keys), a reused
        prefix is read with the state its prompt left at its end: each group
        keeps `prefix_states` of them, taken at a prompt's deepest shareable
        page boundary and every `prefix_state_every` pages below it, a piece
        cut to end there, and a request reuses pages as deep as a state is
        kept (`dew.inference.pages.States`). `host_pages` keeps that many more
        prefix pages in host memory, split over the groups: a cached page the
        pool reclaims goes to the host first, and a prompt that shares it
        reads it back into a fresh page before its prefill
        (`dew.inference.pages`), so a prefix cache holds more than the
        device's pages. Where rows keep a state beside their pages, a state
        giving way goes to the host too, as many states as the bytes of
        `host_pages` pages hold.

        `prefill_mesh` prefills the admitted prompts on a mesh of their own,
        as MaxEngine's and vLLM's disaggregated serving does: the server keeps
        a copy of its weights there, placed as on its own mesh, prefills each
        admission's rows over it and moves their decoder state to the decoding
        mesh, where the rows are seated and decode; a request draws what it
        draws on one mesh. The rows prefill whole over a dense cache.

        Weights on a mesh are served on that mesh. The slots, the admission
        and the pages are split over its row axes, so the number of row
        groups must divide the slots and the admission. The admission
        defaults to the largest multiple of the group count up to eight rows
        an iteration. The model decodes its stack and sequences whole on a
        mesh with a stage or sequence axis (`dew.nn.sharding.whole`). On a
        mesh over several processes each process seats and reads its own
        groups' rows and the pool steps the server together (`run`).

        `decode_steps` runs that many iterations per device call, so the host
        launches the step's kernels once per call; on a tensor axis those
        launches take about as long as the step. Requests are seated, and
        draws read, only at call boundaries, so a request waits up to
        `decode_steps` iterations for its slot. The default admission seats
        that many iterations' rows per call. The draws are the same for any
        value. More iterations pay off where the host's launches leave the
        devices idle, as across an NVLink pair at 128 slots
        (docs/concepts/inference.md). On one RTX 4080, which was already
        busy, more iterations were slower at 32 and 128 slots, and at 64
        slots only two iterations gained, by under 1%. A call seats requests
        only before its first iteration, so the slots take more iterations
        to fill (docs/performance.md).

        A server draws at the progress its task draws at (`TextGeneration.progress`), the run's end or a
        run's, and `reload` moves it to the version it serves.
        """
        mesh = task.mesh
        policy = task.controls()
        transforms, stopping, strategy = policy.components()
        groups = row_groups(mesh)
        model, rows, rounded = _served_rows(task, cache, strategy, prefill_mesh, chunk, slots, capacity,
                                            groups, decode_steps)
        with task.pinned():  # Its run's kernel pins, which every step it serves traces under (`_context`).
            return cls(
                model,
                task.placed,
                task.processor,
                # The caller's policy as the task holds it, its stop strings uncompiled and its criteria its
                # own, so a server's draws are read against what ends them
                # (`dew.inference.rollouts.check_ending`) and a caller reuses it whole; what it compiles to
                # is the server's `transforms` and `stopping`.
                sampling=dataclasses.replace(task.sampling, pad_token_id=policy.pad_token_id),
                transforms=transforms,
                stopping=stopping,
                grammar=strategy.grammar if isinstance(strategy, Sample) else None,
                rows=rows,
                slots=slots,
                capacity=rounded,
                admission=(max(groups, min(slots, 8 * decode_steps) // groups * groups) if admission is None
                           else admission),
                default_budget=task.max_new_tokens,
                max_length=task.max_length,
                decode_steps=decode_steps, prefix=task.prefix, precision=task.precision,
                progress=task.progress, prefill_mesh=prefill_mesh, n=task.n,
            )

    @property
    def cache(self) -> Variables:
        """The resident cache, updated in place by every step."""
        return joined(self._resident, self._carried).decoder.cache

    @property
    def reuses_prefixes(self) -> bool:
        """Whether a request may read an earlier one's prefix pages (`from_task`'s `prefix_cache`): an
        earlier prompt's, or the history a finished one drew (`PagedRows.finished`)."""
        return isinstance(self.rows, PagedRows) and any(part.prefix_cache for part in self.rows.pages)

    @property
    def occupancy(self) -> int:
        """The number of rows the host knows to be running, one step behind the device."""
        return len(self._rows)

    @property
    def queued(self) -> int:
        return len(self._waiting.queue)

    @property
    def busy(self) -> bool:
        """Whether a request waits or runs, or a call's draws wait to be read."""
        return bool(self._waiting.queue or self._rows or self._pending is not None)

    def reload(self, variables: Variables, progress: Progress | None = None, *,
               borrowed: bool = False) -> None:
        """Install a new snapshot before the next step. Serialize this call with `step`. Shapes,
        static fields and nonfloating dtypes must match. Floating leaves are cast to the served
        dtype. Give `progress` only in the form the server was built with.

        By default the server owns its copy and callers can donate the inputs immediately. Set
        `borrowed=True` only if the input buffers remain unchanged until release. Compatible
        arrays then stay where they are. Banked layers are restacked as needed.

        A running row retains its cache; one a full pool preempts later prefills its prompt and draws again
        under the weights served then. Old prefixes stop being shared. A speculative server
        requires every request to finish before reload because it starts its next block with
        scores from the previous snapshot. A released server opens a fresh cache."""
        if self.rows.placement.plan is not None and self._rows:
            raise ValueError("a server drawing speculative blocks reloads with no row running, as a running "
                             "row's next block opens on logits the old weights scored; settle its requests "
                             "(run) first")
        if progress is not None and (progress.updates is None) != (self.progress.updates is None):
            raise ValueError("a server serves the run's end or a run's progress, as it was built; build it "
                             "from a task at a run's progress (LMObjective.policy) to serve a run's versions")
        # Check and cast on the stored layers before stacking could promote an integer row into
        # a float bank. Rebuild the server's layout under the choices it opened with.
        sites, staged, served = self._scanned
        # A tree laid out as the served one already, leaf for leaf (a one-stage state's next snapshot), is
        # checked whole where it lies, its banks never cut and stacked again; any other layout is cut onto
        # its layers first.
        laid_out = staged and [path for path, _ in jax.tree_util.tree_flatten_with_path(variables)[0]] == [
            path for path, _ in jax.tree_util.tree_flatten_with_path(self._source_shapes)[0]]
        with self._context():
            if laid_out:
                incoming = checked(variables, self._source_shapes)
            else:
                incoming = normalized(stored_layers(self.model, variables), self._layered_shapes)
                if staged:
                    incoming = normalized(restaged(sites, incoming, served), self._source_shapes)
        # Packed where its members are, a group holding a host member on the host
        # (`projections._concatenated`), each leaf placed once, on the served placement (`reloaded`,
        # row 10822), straight into the layout the step reads it in (`parameter_formats`); a prefill mesh's
        # copy placed from it on its own.
        packed = pack_projections(incoming, self._weight_groups)
        self.variables = reloaded(packed, self.variables, borrowed=borrowed, formats=self._weight_formats)
        if self.prefill_mesh is not None:
            self._prefill_variables = _on_mesh(self.variables, self.prefill_mesh)
        self._bindings.clear()
        if progress is not None:
            self.progress = progress
        self.rows.reloaded()
        if self.released:
            with self._context():
                self._open()

    def submit(self, prompt: Prompt, max_new_tokens: int | None = None, *,
               key: int | jax.Array, adapter: str | None = None, loop_passes: int | None = None) -> Ticket:
        """Queue a single prompt from any thread. The ticket resolves to its `Generation` when all
        continuations finish. A zero token budget resolves immediately. Without an explicit budget
        the task's `max_new_tokens` or the remainder of its `max_length` applies.

        Use text, a token row or `ModelInputs` with standard positions and no media. Context and
        block groups travel with the row. Set `adapter` for an `AdapterSet`, or omit it for the base.
        Set `loop_passes` to run a looped model's block that many passes for the request, from one to the
        loop's count, or omit it for every pass: while a request of its rows gives one, the server steps
        the one program that runs each row at its own count (`Dense.counted`), and the program of every
        pass otherwise."""
        # One row's key, folded the way `RowPlan.keys` folds row zero.
        return self._enqueued(prompt, max_new_tokens, _seed(key, self.prng), 0, adapter, loop_passes)

    def cancel(self, ticket: Ticket) -> None:
        """Withdraw `ticket`'s request, from any thread: one still waiting is dropped where it would seat
        (the ticket's own `cancel`), and one running is retired at the next step, each of its rows' slots
        drawing nothing more from that step and its pages back before any request seated after reads them
        (`_retired`), its ticket settled with `CancelledError` (row 17628: a rollout its scheduler cancelled
        kept its slot and its pages to its budget's end). A finished request is left as it is."""
        if ticket.done() or ticket.cancel():
            return
        with self._withdrawal:
            self._withdrawing.add(ticket)
        self.arrived()

    def _enqueued(self, prompt: Prompt, max_new_tokens: int | None, seed: int | jax.Array,
                  fold: int, adapter: str | None = None, passes: int | None = None) -> Ticket:
        """One ticket covers every continuation in draw order. Each continuation has its own pages. Every
        continuation queues under one admission (`Kind.admitting`): an engine closing takes all or none."""
        if self.released:
            raise ValueError("a released server admits a request once reload hands it weights")
        first = self._prepared(prompt, max_new_tokens, seed, fold, adapter, passes=passes)
        rows = [first, *(dataclasses.replace(self._prepared(prompt, max_new_tokens, seed, fold, adapter,
                                                            continuation, passes), ticket=first.ticket,
                                             continuation=continuation)
                         for continuation in range(1, self.n))]
        # The queue alone changes under the fence; a row of no budget settles after it, its callbacks free to
        # submit or close.
        with self.admitting():
            for row in rows:
                if row.budget:
                    self._waiting.append(row)
                else:
                    self._waiting.check()
        self.arrived()
        for row in rows:
            if not row.budget:
                self._finish(row, terminated=False)
        return first.ticket

    def _prepared(self, prompt: Prompt, max_new_tokens: int | None, seed: int | jax.Array, fold: int,
                  adapter: str | None = None, continuation: int = 0, passes: int | None = None) -> Row:
        names = adapter_names(self.model)
        if adapter is not None and adapter not in names:
            raise ValueError(f"this server's model holds no adapter named {adapter!r}"
                             + (f": it holds {', '.join(names)}" if names else ""))
        chosen = -1 if adapter is None else names.index(adapter)
        passes = self._own_passes(passes)
        positions = None
        context = None
        if isinstance(prompt, (str, ModelInputs)):
            inputs = prepared_inputs(self.processor, prompt, images=None)
            conditioning = dict(inputs.conditioning)
            if self.cross is not None and CONTEXT in conditioning:
                context = self._request_context(conditioning.pop(CONTEXT),
                                                  conditioning.pop(CONTEXT_LENGTHS, None))
            # The prompt's layout, its coordinates or its flat fields (`laid_coordinates`): one document.
            laid = laid_coordinates(inputs.token_fields)
            if (set(inputs.token_fields) - {VALIDITY_FIELD, POSITIONS_FIELD, COORDINATES_FIELD, *GROUPS}
                    or conditioning or (laid is not None and laid.segments is not None)):
                raise ValueError(
                    "a served prompt carries tokens, validity, positions, image and block groups and a "
                    "cross-attention decoder's context only; media, packed documents and custom token "
                    "fields do not slot"
                )
            ids = np.asarray(inputs.tokens)
            fields = {name: np.asarray(value) for name, value in inputs.token_fields.items()
                      if name in GROUPS}
            valid, positions = token_validity(inputs.token_fields), token_positions(inputs.token_fields)
            if valid is not None:
                fields[VALIDITY_FIELD] = np.asarray(valid)
            positions = None if positions is None else np.asarray(positions)
        else:
            ids = host_token_rows(np.atleast_2d(np.asarray(prompt)))
            fields = {}
        if ids.shape[0] != 1:
            raise ValueError("submit takes one prompt; call the server with a batch")
        # Sized before the padding goes, by the rows' width, as the task sizes the same rows.
        budget = generation_budget(max_new_tokens, self.default_budget, self.max_length, ids.shape[1])
        processor = self.processor
        spelling = None if processor is None else (lambda token: processor.spelling([token]))
        valid = check_inputs(self.model, ids, fields, budget, self.sampling, 1, capacity=self.capacity,
                             spelling=spelling).astype(bool)
        refuse_closed_holes(self.model, valid, "a server's prefill")
        if positions is not None and (positions.shape != valid.shape or not np.array_equal(
                positions[valid], (np.cumsum(valid, axis=1) - 1)[valid])):
            raise ValueError("a served prompt cannot carry noncanonical positions")
        self.rows.refuse(int(valid[0].sum()), budget)
        tokens = ids[0][valid[0]].astype(np.int32)
        # The prompt's own blocks, or the prefix run's where it carries none (`with_served_blocks`, which
        # refuses a prompt shorter than an int prefix); a group field no layer reads is not slotted, as the
        # model's call reads none of it.
        fields = with_served_blocks(fields, valid, self.prefix)
        groups = {name: np.asarray(fields[name])[0][valid[0]].astype(np.int32)
                  for name in GROUPS if name in fields and name in self.group_fields}
        salt = b""
        if context is not None or groups or self.keyed or chosen >= 0 or passes is not None:
            hasher = hashlib.blake2b(digest_size=16)
            if chosen >= 0:
                # A prompt's keys are its adapter's: its prefix pages are shared under that adapter alone.
                hasher.update(b"adapter" + np.int32(chosen).tobytes())
            if passes is not None:
                # A looped model's passes past a row's count write none of its keys, and a cache its passes
                # share holds the last one's: its prefix pages are shared at its count alone.
                hasher.update(b"passes" + np.int32(passes).tobytes())
            if self.keyed:
                # A cached memory rounds by the request's own key (`dew.nn.kv_cache.ROUNDING_KEYS`), so the
                # state after a prefix is that key's: the prefix is shared only under one key, a
                # continuation's past its first folded again (`_row_keys`).
                hasher.update(b"seed" if isinstance(seed, int) else b"key")
                hasher.update(np.asarray(seed).tobytes() + np.int64(fold).tobytes())
                if continuation:
                    hasher.update(b"continuation" + np.int64(continuation).tobytes())
            if context is not None:
                # The context's dtype too, so equal bytes of another dtype salt apart.
                array_fingerprint(hasher, np.asarray(context))
            if groups:
                # A token's keys read its whole group, wherever its members lie, and what each member reads,
                # so a prompt's keys depend on its tokens and groups up to its last grouped token: its prefix
                # pages are shared only with a prompt that agrees with it there.
                grouped = np.any([held >= 0 for held in groups.values()], axis=0)
                reach = int(np.flatnonzero(grouped)[-1]) + 1 if grouped.any() else 0
                for name, held in groups.items():
                    hasher.update(name.encode())
                    hasher.update(held[:reach].tobytes())
                hasher.update(tokens[:reach].tobytes())
            salt = hasher.digest()
        return Row(tokens, budget, seed, fold, Ticket(), context=context, salt=salt, groups=groups,
                    adapter=chosen, passes=passes)

    def _own_passes(self, passes: int | None) -> int | None:
        """A request's count of a looped model's passes (`submit`'s `loop_passes`), None where it runs every
        pass, the loop's own count among them, which every model and cache runs; refused for a model that
        loops none of its layers, a count outside one to the loop's, and a fewer one its decode runs none of
        (`dew.sampling.text.passes_floor`); over a pool of pages too, whose slots of a row's tokens keep its
        last pass's entries where the loop's passes share a cache (`kv_retention.kept_rows`, row 17480)."""
        if passes is None:
            return None
        loop = self.model.loop if isinstance(self.model, Looped) else None
        if loop is None:
            raise ValueError(f"loop_passes={passes} runs no count of passes here: the model loops none of "
                             "its layers")
        if type(passes) is not int or not 1 <= passes <= loop.steps:
            raise ValueError(f"loop_passes runs from 1 to the loop's {loop.steps} passes, got {passes!r}")
        if passes == loop.steps:
            return None
        floor, refusal = passes_floor(self.model, self.rows.placement.plan)
        if passes < floor:
            raise ValueError(f"loop_passes={passes} runs no count of passes here: {refusal}")
        return passes

    def _book_capture(self, slot: int, row: Row) -> None:
        """Keep the state the call leaves in `slot` where the row's piece ends at a boundary it keeps
        (`Row.snapshots`, `PagedRows.kept`). An entry two rows book in one call keeps the later
        booking's state, as `States` names it."""
        if row.prefilled not in row.snapshots or not isinstance(self.rows, PagedRows):
            return
        if (entry := self.rows.kept(row)) is not None:
            # A later booking of one entry replaces an earlier.
            self._captures = [*_without(self._captures, entry), (slot, entry)]

    def _piece_end(self, row: Row) -> int:
        """Where the row's next prefill piece ends: the prompt's end, or `chunk` tokens on when the rows
        prefill in pieces, and on past `chunk` to the last member of a group the cut would split, a block
        or an image. A layer reads a group whole, so its tokens' keys and values are computed in one piece:
        a group longer than `chunk` is one longer piece. A page boundary whose state the row keeps
        (`Row.snapshots`) ends the piece before it, so the state the call leaves is that boundary's."""
        length, chunk = len(row.prompt), self.rows.chunk
        end = length if chunk is None else min(length, row.prefilled + chunk)
        # A group's members need not be adjacent: the cut moves past the last member of every group with
        # members on both sides of it, until none straddles it.
        spans = [(int(members[0]), int(members[-1])) for held in row.groups.values()
                 for group in np.unique(held[held >= 0]) for members in [np.flatnonzero(held == group)]]
        while (last := max((last for first, last in spans if first < end <= last), default=None)) is not None:
            end = last + 1
        # A boundary whose state is kept for a later prompt ends a piece, where no group straddles it.
        return next((boundary for boundary in row.snapshots if row.prefilled < boundary < end
                     and not any(first < boundary <= last for first, last in spans)), end)

    def _request_context(self, embeddings: ArrayLike, lengths: ArrayLike | None) -> np.ndarray:
        """A request's context as its real tokens on the host, `[length, features]`, in the dtype
        the model reads a context in (`CrossAttending.context_dtype`), refused where it is not one
        row of the model's width, counts tokens it does not hold, or holds more than the
        cross-attention layers cache (`CrossBlocks.context_length`)."""
        assert self.cross is not None
        cross, features, dtype = self.cross
        # Checked where it is, on the host: admission places the batch (`_admit`), never the request.
        given, counts, _ = CrossContext.checked({CONTEXT: embeddings, **(
            {} if lengths is None else {CONTEXT_LENGTHS: lengths})}, np)
        tokens = np.asarray(given, dtype)
        # The count as given, before the cache's int32 holds it, where a wider one would wrap.
        counted = np.asarray(counts)
        if tokens.shape[0] != 1 or tokens.shape[-1] != features:
            raise ValueError(f"a request's context is one row of {features}-wide tokens, got {tokens.shape}")
        length = int(counted.reshape(-1)[0])
        if not 0 <= length <= tokens.shape[1]:
            raise ValueError(f"a request's context counts {length} real tokens of its {tokens.shape[1]}")
        if length > cross.context_length:
            raise ValueError(f"the cross-attention layers keep at most {cross.context_length} context "
                             f"tokens a row, got {length}")
        return tokens[0, :length]

    def step(self) -> None:
        """Advance the running rows, seat new ones and resolve finished requests. One thread owns
        stepping. The previous call's device results can overlap the current call."""
        while True:
            (pending, _), said = self._agreed("serving step", self._seated, lambda held: held[1])
            retired = sorted({slot for held in said for slot in held["retired"]})
            if retired:
                self._stopped(retired)
            if part := max(held["part"] for held in said):
                # A pool its rows' pages outgrow grows on every process, which then seat again (`_seated`).
                self._grow_pool(part)
                continue
            self._agreed_ready = all(held["ready"] for held in said)
            if not any(held["busy"] for held in said):
                # Nothing to run anywhere: the host reads the last call's draws, and the slots of rows
                # withdrawn are free for the next seating (row 17650: held until a step that ran, an empty
                # call a request seated after paid first).
                self._settle()
                self._retiring.clear()
                return
            if any(held["running"] for held in said):
                break
            holding = any(held["holding"] for held in said)
            if not (holding or any(held["retiring"] for held in said)):
                # Work is left that no seating took (a request queued after the seating read the queue) and
                # no slot a step frees: the next step seats it, no call driving no row (row 17725's review).
                self._settle()
                return
            # Requests wait, and no row runs anywhere, the slots they would take held only until the last
            # call's draws there are read or a finished row's state is kept: read them, keep those states,
            # free the slots and seat again, never an empty call first (row 17684: a one-slot server's
            # replacement queued as its occupant was withdrawn waited through a whole call that drove no row;
            # row 17726: a continuation queued behind a finished row's capture hold alike).
            self._settle()
            self._retiring.clear()
            if holding:
                finished = self._agreed("serving captures", self._finished_said, lambda held: held)[1]
                with self._context():
                    self._kept_states([(slot, entry) for held in finished for slot, entry in held])
        restores = [tuple(pair) for held in said for pair in held["restores"]]

        def admitted() -> tuple[tuple[Admission | None, list[np.ndarray]], dict]:
            admission = self._admit(pending, max(held["waiting"] for held in said),
                                    max(held["widest"] for held in said),
                                    sorted({name for held in said for name in held["fields"]}))
            if isinstance(self.rows, PagedRows):
                # A history whose entry a prompt's state took this seating keeps nothing (`States.withdrawn`).
                withdrawn = self.rows.withdrawn()
                self._finished = [(slot, entry) for slot, entry in self._finished if entry not in withdrawn]
            # The drawing rows' pages their tables lack, which the call reads (`_grown`).
            tables, grew = self._tables()
            return (admission, tables), {"captures": [list(pair) for pair in self._captures],
                                         "finished": [list(pair) for pair in self._finished],
                                         "tables": grew, **self._owed()}

        # The admission is built on every process, and a failure building it stops every one, as the
        # seating's does; each process's captures and page copies come back with it.
        ((admission, tables), _), booked = self._agreed("serving admission", admitted, lambda held: held[1])
        captures = [tuple(pair) for held in booked for pair in held["captures"]]
        finished = [tuple(pair) for held in booked for pair in held["finished"]]
        spills, uploads, state_spills, state_uploads = (
            [tuple(pair) for held in booked for pair in held[name]]
            for name in ("spills", "uploads", "state_spills", "state_uploads"))
        with self._context():
            # A finished row's state first, before a spill reads its entry or a restore seats it.
            self._kept_states(finished)
            # Spills read reclaimed pages before anything writes them.
            self._transferred(spills, uploads)
            # A state giving way goes to the host, and one a seated row reads comes back, before restores.
            self._moved_states(state_spills, state_uploads)
            if restores:
                self._resident, self._carried = self._movers["restored"](
                    self._resident, self._carried, self._states, *_padded(restores, self.slots, 0))
                self._restores = []
            if any(held["tables"] for held in booked):
                self._resident, self._carried = self._movers["written_tables"](
                    self._resident, self._carried, *self._placed(tables))
            # Each row at its own count of a looped model's passes while a seated row on any process gives
            # one, the one program of every count, compiled at the first (`Dense.counted`); a decoding step at
            # the reach its rows' slots take (`_reached`).
            counted = any(held["counted"] for held in said)
            reach = None if admission is not None else self._reached(max(held["reach"] for held in said))
            placement = dataclasses.replace(self.rows.placement, counted=counted, reach=reach)
            if admission is not None and self.prefill_mesh is not None:
                admission = self._prefilled_elsewhere(admission, placement)
            program = self._over.taken(placement, admission)
            call = placement, None if admission is None else tuple(
                leaf.shape for leaf in jax.tree.leaves(admission))
            if call not in self._calls:
                self._calls[call] = placement, shapes_of(admission)
            for row in self._rows.values():
                row.held = row.due
            error, (self._resident, self._carried, draws) = program(
                self.model, self.variables, self.pad_id, placement, self.decode_steps,
                self._resident, self._carried, admission, self.transforms, self.stopping, self.grammar,
                self.progress, self.sampling.head)
            if captures:
                self._states = self._movers["captured"](self._states, self._resident, self._carried,
                                                        *_padded(captures, self.admission, 1))
                self._captures = []
        self._extent = max(held["reach"] for held in said)
        if ahead := max(held["ahead"] for held in said):
            self._compile_ahead(ahead)
        self.steps += self.decode_steps
        self._settle()
        # The call just made draws nothing at a withdrawn row's slot (`_stopped`), and the one before it has
        # been read: the slot is free for the next seating.
        self._retiring.clear()
        self._pending = (error, draws)

    def _finished_said(self) -> JSON:
        """This process's finished rows whose states a capture keeps (`_kept_history`), `(slot, entry)`
        each, as every process agrees on them (`_agreed`)."""
        return [[slot, entry] for slot, entry in self._finished]

    def _kept_states(self, finished: list[tuple[int, int]]) -> None:
        """Keep each finished row's state at the entry its history names (`finished`, every process's `(slot,
        entry)`, `_kept_history`), an admission's width of them a call of the capture's one program, and free
        the slots their capture held (`_holding`)."""
        for start in range(0, len(finished), self.admission):
            self._states = self._movers["captured"](
                self._states, self._resident, self._carried,
                *_padded(finished[start:start + self.admission], self.admission, 1))
        self._finished = []
        self._holding.clear()

    def _stopped(self, slots: list[int]) -> None:
        """The device's `slots`, every process's retired rows' (`_retired`), drawing nothing more from the
        next call on (`Slots.active`), none of their tokens unfed (`DecoderState.pending`, a free slot's): a
        call after writes none of the pages their rows gave back, which a request seated after them reads."""
        carried = self._carried
        held = np.zeros(carried.active.shape, bool)
        held[slots] = True
        stopped = jax.device_put(held, carried.active.sharding)
        decoder = carried.decoder
        if decoder.pending is not None:
            decoder = dataclasses.replace(decoder, pending=jnp.where(stopped, -1, decoder.pending))
        self._carried = dataclasses.replace(carried, decoder=decoder, active=carried.active & ~stopped)

    def _admitted_types(self) -> StateTypes:
        """The recurrent state leaves a row carries between prefill and decode."""
        share = self.admission // self.groups
        blank = self._admit([[] for _ in range(self.groups)], share, 1, [])
        assert blank is not None
        if self.prefill_mesh is None:
            return admitted_types(self.model, self.variables, self.pad_id, blank, self.rows.placement,
                                  self.progress)
        rows = self._on_prefill_mesh(blank)
        with self._prefilling():
            traced = self._prefill.trace(self.model, self._prefill_variables, self.pad_id,
                                                self.rows.placement, rows, self.progress, False)
        return StateTypes.of(traced.out_info[0])

    def _on_prefill_mesh(self, admission: Admission) -> Admission:
        """`admission` on the prefill mesh, its rows split over the mesh's row groups where they divide,
        else each device's all."""
        assert self.prefill_mesh is not None
        mesh = self.prefill_mesh
        split = admission.slots.shape[0] % row_groups(mesh) == 0
        return _moved(admission, NamedSharding(mesh, P(batch_axes(mesh) or None) if split else P()),
                      phase="an admission to the prefill mesh")

    def _prefilling(self) -> contextlib.AbstractContextManager:
        """The prefill mesh's context: each weight whole on it (`FORWARD`), whether or not the decode has a
        mesh of its own."""
        assert self.prefill_mesh is not None
        stack = contextlib.ExitStack()
        for context in (jax.set_mesh(self.prefill_mesh), whole(), placing(FORWARD)):
            stack.enter_context(context)
        return stack

    def _prefilled_elsewhere(self, admission: Admission, placement: Placement) -> Admission:
        """Transfer a row from the prefill mesh onto its serving slots, prefilled as the step's `placement`
        prefills it."""
        assert isinstance(placement, Dense) and self.prefill_mesh is not None
        rows = self._on_prefill_mesh(admission)
        with self._prefilling():
            prefilled = self._prefilled(self.model, self._prefill_variables, self.pad_id, placement, rows,
                                        self.progress)
        # Onto the decoding rows: the server's mesh's, or the default device's, where an unmeshed state is.
        return dataclasses.replace(admission, prefilled=_moved(
            prefilled, default_placement() if self._admitted is None else self._admitted,
            phase="prefilled rows to the decoding mesh"))

    def _owed(self) -> dict[str, list[list[int]]]:
        """The page copies this process's seating owes (`dew.inference.pages.Transfers`), by the pool's and
        the host tier's global page and slot: its groups' pages and slots lie at their groups' offsets."""
        if not isinstance(self.rows, PagedRows):
            return {"spills": [], "uploads": [], "state_spills": [], "state_uploads": []}
        per, host = self.rows.pages[0].pool, self.rows.pages[0].host
        owed = [(group, self.rows.pages[group].drained()) for group in self._local]
        # The row states' moves, by the store's global entry and its own host tier's global slot.
        entries = self.rows.states
        state_host = 0 if self.rows.pages[0].states is None else self.rows.pages[0].states.host.slots
        moved = [(group, (([], []) if part.states is None else part.states.drained()))
                 for group, part in ((group, self.rows.pages[group]) for group in self._local)]
        return {"spills": [[group * per + page, group * host + slot] for group, held in owed
                           for page, slot in held.spills],
                "uploads": [[group * host + slot, group * per + page] for group, held in owed
                            for slot, page in held.uploads],
                "state_spills": [[group * entries + entry, group * state_host + slot]
                                 for group, (spills, _) in moved for entry, slot in spills],
                "state_uploads": [[group * state_host + slot, group * entries + entry]
                                  for group, (_, uploads) in moved for slot, entry in uploads]}

    def _transferred(self, spills: Sequence[tuple[int, int]], uploads: Sequence[tuple[int, int]]) -> None:
        """Make the page copies every process's seating owes before the step's program writes any page: each
        reclaimed prefix page out to its host slot, then each shared one back from its slot into its fresh
        page (`_host_moves`)."""
        if self._host is None:
            return

        def write(pages: np.ndarray, held: Variables) -> None:
            self._resident, self._carried = self._movers["written_pages"](
                self._resident, self._carried, pages, held)

        assert isinstance(self.rows, PagedRows)
        self._host_moves(spills, uploads, self._host, self.rows.pages[0].host,
                         phase="the prefix cache's spilled pages",
                         read=lambda pages: self._movers["read_pages"](self._resident, self._carried, pages),
                         write=write, shapes=lambda count: page_shapes(self._resident, self._carried, count))

    def _moved_states(self, spills: Sequence[tuple[int, int]], uploads: Sequence[tuple[int, int]]) -> None:
        """Make the row state moves every process's seating owes before the step's restores
        (`dew.inference.pages.States`): each entry giving way out to its host slot, then each host state a
        seated row reads back into its entry (`_host_moves`)."""
        if self._host_states is None or self._states is None:
            return
        states = self._states

        def write(entries: np.ndarray, held: Variables) -> None:
            self._states = self._movers["written_entries"](self._states, entries, held)

        assert isinstance(self.rows, PagedRows) and self.rows.pages[0].states is not None
        self._host_moves(spills, uploads, self._host_states, self.rows.pages[0].states.host.slots,
                         phase="the prefix cache's spilled row states",
                         read=lambda entries: self._movers["read_entries"](self._states, entries),
                         write=write,
                         shapes=lambda count: entry_shapes(states, count))

    def _host_moves(self, spills: Sequence[tuple[int, int]], uploads: Sequence[tuple[int, int]],
                    tier: dict[int, list[np.ndarray]], host: int, *, read: Callable[[np.ndarray], Variables],
                    write: Callable[[np.ndarray, Variables], None], shapes: Callable[[int], Variables],
                    phase: str) -> None:
        """Move a device store's places (a pool's pages, a row state store's entries) to and from the host
        `tier` of `host` slots a group: each spilled place out to its slot, `read` a fixed number a call,
        then each uploaded slot back into its place, `write` a fixed number a call, so one program of each
        serves every step. A process keeps the slots of its own groups, and hands the places written in a
        row per group, its groups' rows its own (`_placed`), each group's at most as many as its share of
        an admission reads."""
        assert isinstance(self.rows, PagedRows)
        width = self.admission * self.rows.width
        for start in range(0, len(spills), width):
            batch = spills[start:start + width]
            places, _ = _padded(batch, width, 1)
            read_out = read(places)
            # A pool's places come home with every process agreeing; a server of one process's alone.
            leaves = (jax.tree.leaves(collective_host(read_out, phase=phase)) if self.pooled
                      else pinned_get(jax.tree.leaves(read_out)))
            for index, (_, slot) in enumerate(batch):
                if slot // host in self._local:
                    tier[slot] = [np.asarray(leaf)[index].copy() for leaf in leaves]
        share = width // self.groups
        by_group = [[pair for pair in uploads if pair[0] // host == group] for group in range(self.groups)]
        held_shapes = shapes(share)
        for start in range(0, max(map(len, by_group)), share):
            places = np.full((self.groups, share), DROPPED, np.int32)
            held = [np.zeros((len(self._local), *leaf.shape), leaf.dtype)
                    for leaf in jax.tree.leaves(held_shapes)]
            for group, pairs in enumerate(by_group):
                for index, (slot, place) in enumerate(pairs[start:start + share]):
                    places[group, index] = place
                    if group in self._local:
                        for rows, held_place in zip(held, tier[slot], strict=True):
                            rows[self._local.index(group), index] = held_place
            write(places, jax.tree.unflatten(jax.tree.structure(held_shapes), self._placed(held)))

    def run(self) -> None:
        """Step until every queued and running request has resolved. A step that fails stops the server:
        every request it holds settles with the failure (`fail`), which `run` raises."""
        try:
            while any(self._agreed("serving run", self._busy, bool)[1]):
                self.step()
            self._settle()
        except BaseException as failure:
            self.fail(failure)
            raise

    def _busy(self) -> bool:
        """Whether a request of this process's waits for a slot or holds one, refused once the server
        failed."""
        self._waiting.check()
        return bool(self._waiting.queue or self._rows)

    def _agreed[T](self, phase: str, operation: Callable[[], T],
                   said: Callable[[T], JSON]) -> tuple[T, list]:
        """`operation`'s outcome on this process, and what `said` gives of each process's, in rank order,
        for the choices each step makes alike on every process (whether it runs, how many rows a group
        admits and how wide, which fields they carry, which states it restores): this process's alone on
        a mesh within one process. On a mesh over several, a process whose `operation` fails stops every
        process at the agreement, as `dew._coordination.agreed` does. A step is one program every process
        enters, so a server over several processes is stepped on each of them together, through `run` or
        `step`, not by an `Engine` of each's own."""
        if not self.pooled:
            held = operation()
            return held, [said(held)]
        held, words = agreed_reads(phase, (operation() for _ in range(1)), said)
        assert held is not None, "a step's local phase returns its outcome"
        return held, words

    def __call__(
        self,
        prompts: str | Sequence[str] | Sequence[Sequence[int]] | ModelInputs,
        max_new_tokens: int | None = None,
        *,
        key: int | jax.Array,
        first: int = 0,
        loop_passes: int | None = None,
    ) -> list[Generation]:
        """Submit a batch, run it through, and return its generations in order, each row at a looped
        model's `loop_passes` where given (`submit`'s).

        Row `i` draws with the request key folded by `first + i`, as the same
        batch through `TextGeneration` would where it is a pool's rows from
        global row `first` on. Each row is validated as `submit` validates
        one. A prompt that continues an earlier request's whole history reads
        the full pages that request named of it (`PagedRows.finished`), and
        its state at the history's end where rows hold state and the history
        ends at a page's end, so a turn of a conversation prefills what
        follows its last full page.
        """
        base = _seed(key, self.prng)
        inputs = prepared_inputs(self.processor, prompts, images=None)
        tickets = [self._enqueued(inputs.take_rows(jnp.arange(index, index + 1)), max_new_tokens, base,
                                  first + index, passes=loop_passes)
                   for index in range(inputs.tokens.shape[0])]
        self.run()
        return [ticket.result() for ticket in tickets]

    def _claimed(self, row: Row) -> bool:
        """Whether the row runs as it is seated: a request's first seated continuation claims its ticket,
        which can no longer be cancelled. One cancelled while it waited is dropped, its slot free and its
        reservation back, and so is each of its continuations, its ticket told once."""
        if row.ticket not in self._dropped and (row.ticket.running()
                                                or row.ticket.set_running_or_notify_cancel()):
            return True
        self._dropped[row.ticket] += 1
        if self._dropped[row.ticket] == self.n:
            del self._dropped[row.ticket]
        return False

    def _seated(self) -> tuple[list[list[tuple[int, Row]]], dict]:
        """Seat queued requests in free slots, then pick this step's prompt pieces: each group's rows
        still prefilling, oldest first, its share of `admission` a step; and what every process agrees
        on before the step (`_agreed`): whether this process has work, its most pieces a group and its
        widest piece, its pieces' group fields and the states it restores. A piece is the rest of the
        prompt, or at most `chunk` tokens when the rows prefill in pieces, but for a prefix block the cut
        would split, which goes whole (`_piece_end`); the slots of the rows it retired (`_retired`), which
        every process stops before the step (`step`); and whether a row runs here, and whether a slot here
        waits only for the call in flight to be read (`_retiring`), which `step` reads and seats again.

        Before it seats, each drawing row takes the pages its next call's draws reach (`_grown`), a pool at
        its most preempting the rows seated last. Where a pool that grows lacks them, or lacks a waiting
        request's while a slot is free, it seats nothing more and asks for the part that holds them (`part`,
        0 for none), which every process grows its pool to before it seats again (`step`): once every process
        has a larger pool's programs ready (`_grows`), a waiting request keeping its place until then unless
        nothing runs. `ahead` is the part to compile behind the steps (`_foreseen`). `reach` is the
        most slots one of its rows holds once the call runs, which a decoding step reads to
        (`Dense.reach`)."""
        retired = self._retired()
        self._waiting.check()
        part = self._grown(retired)
        size, share = self.slots // self.groups, self.admission // self.groups
        # Another process's groups hold no slot this one seats.
        free = [[slot for slot in range(group * size, (group + 1) * size)
                 if slot not in self._rows and slot not in self._holding and slot not in self._retiring]
                if group in self._local else [] for group in range(self.groups)]
        # Each group's prompt pieces left this step: its share, less its rows still prefilling, which take
        # theirs first (`pending` below).
        room = [share - sum(slot // size == group and row.prefilled < len(row.prompt)
                            for slot, row in self._rows.items()) for group in range(self.groups)]
        seated = [] if part else self.rows.seat(self._waiting.queue, free, room, self._claimed)
        if (not part and isinstance(self.rows, PagedRows) and self.rows.short
                and self.rows.pages[0].count < self.rows.most
                and (self._grows or not (self._rows or seated or self._retiring or self._holding))):
            part = self._wanted(self.rows.short)
        # After seating: a request another thread submitted while the queue
        # was read is seated too, and is admitted after it was submitted.
        now = time.perf_counter()
        for slot, row in seated:
            self.prefix_hits += row.prefilled
            if row.ticket.admitted is None:
                row.ticket.admitted = now
            self._seats += 1
            row.seat = self._seats
            self._rows[slot] = row
            if row.restore is not None:
                self._restores.append((slot, row.restore))
        pending: list[list[tuple[int, Row]]] = [[] for _ in range(self.groups)]
        for slot, row in self._rows.items():
            waiting = pending[slot // size]
            if row.prefilled < len(row.prompt) and len(waiting) < share:
                waiting.append((slot, row))
                # Its piece, and where it ends the prompt what the call writes past it (`call_writes`).
                end = self._piece_end(row)
                fed = call_writes(self.decode_steps, self.rows.placement.plan, admitting=True)
                row.due = end if end < len(row.prompt) else min(row.most, end + fed)
        widest = max((self._piece_end(row) - row.prefilled for waiting in pending for _, row in waiting),
                     default=0)
        fields = sorted({name for waiting in pending for _, row in waiting for name in row.groups})
        # Whether a seated row runs a count of a looped model's passes of its own (`Row.passes`).
        counted = any(row.passes is not None for row in self._rows.values())
        # Whether work is left once the seating dropped each request cancelled as it waited (row 17725: read
        # before it, a cancelled request's place in the queue launched a call that drove no row).
        busy = self._busy()
        return pending, {"busy": busy, "waiting": max(map(len, pending)), "widest": widest, "fields": fields,
                         "restores": [list(pair) for pair in self._restores], "counted": counted,
                         "retired": retired, "running": bool(self._rows), "retiring": bool(self._retiring),
                         "holding": bool(self._holding), "part": part, "ready": self._larger_ready(),
                         "ahead": self._foreseen(),
                         "reach": max((row.due for row in self._rows.values()), default=0)}

    def _grown(self, retired: list[int]) -> int:
        """Each drawing row's slots once the next call runs (`Row.due`: the slots its call writes,
        `written`, to its most), oldest seated first, and over a paged cache the pages they reach
        (`PagedRows.grow`). Where its group's part lacks them, a pool that grows asks for the part that
        holds them (returned; 0 where none is asked, and `_seated` seats nothing more), and one at its most,
        or whose larger size still compiles behind the steps (`_grows`), preempts the row its group seated
        last (`_preempted`), as vLLM's scheduler preempts its newest request. A row none was seated after
        asks a pool that grows whether or not its programs are ready, and at its most gives way itself: a
        pool never holds less than a lone row's most (`PagedRows.refuse`)."""
        rows = self.rows
        short = [0] * self.groups
        for slot, row in sorted(self._rows.items(), key=lambda pair: pair[1].seat):
            if slot not in self._rows or row.prefilled < len(row.prompt):
                continue
            row.due = min(row.most, row.held + self.written)
            if not isinstance(rows, PagedRows):
                continue
            while not rows.grow(row):
                last = max(((other, held) for other, held in self._rows.items() if held.group == row.group),
                           key=lambda pair: pair[1].seat)
                if rows.pages[row.group].count < rows.most and (self._grows or last[0] == slot):
                    short[row.group] += rows.needed(row.due) - len(row.pages)
                    break
                self._preempted(*last, retired)
                if last[0] == slot:
                    break
        return self._wanted(max(short)) if any(short) else 0

    def _tables(self) -> tuple[list[np.ndarray], bool]:
        """The pages a drawing row took since the device's table last held its pages (`Row.synced`), each at
        its column, as `(slots, columns, pages)` of this process's groups in order, each group's padded to the
        most its rows take a call (`written` slots' pages a row), a slot at the group's size dropped
        (`table_program`); and whether a row took any. An admitted row's admission writes its table whole."""
        if not isinstance(self.rows, PagedRows):
            return [], False
        size = self.slots // self.groups
        count = size * self.rows.needed(self.written)
        updates = np.zeros((3, len(self._local), count), np.int32)
        updates[0] = size
        filled = [0] * len(self._local)
        for slot, row in self._rows.items():
            if row.prefilled < len(row.prompt) or row.synced == len(row.pages):
                continue
            position = self._local.index(slot // size)
            at = slice(filled[position], filled[position] + len(row.pages) - row.synced)
            updates[0, position, at] = slot % size
            updates[1, position, at] = np.arange(row.synced, len(row.pages))
            updates[2, position, at] = row.pages[row.synced:]
            filled[position] = at.stop
            row.synced = len(row.pages)
        return list(updates.reshape(3, -1)), any(filled)

    def _reached(self, extent: int) -> int | None:
        """The reach of a decoding step whose rows hold at most `extent` slots after it (`Dense.reach`): the
        least power of two from `SHARED_PAGES_FROM` that holds them, so a server compiles a handful of
        decoding steps over its life, each once (`Dispatched`); None, every slot, at the capacity or
        where the cache reads none less (`_reaches`)."""
        if not self._reaches:
            return None
        reach = SHARED_PAGES_FROM
        while reach < extent:
            reach *= 2
        return None if reach >= self.capacity else reach

    def _grow_pool(self, part: int) -> None:
        """Grow each group's part of the pool to `part` pages or the least size past it compiled already,
        every process together (`step`): the ledgers' new pages free (`Pages.extend`), the server's programs
        those over the larger pool (`_taken_over`), and the state moved onto it, every page where its table
        names it (`grown_program`); the old pool's programs go with it."""
        assert isinstance(self.rows, PagedRows)
        held, ahead = self.rows.pages[0].count, () if self._ahead is None else (self._ahead[0],)
        part = min((size for size in (*self._ready, *ahead) if size >= part), default=part)
        with self._context():
            over = self._taken_over(part)
            if held not in over.grown:
                over.grown[held] = self._move_onto(over, self._over)
            for pages in self.rows.pages:
                pages.extend(part)
            _log.info("a server's pool grew to %d pages a group of rows, as its rows' draws reached them",
                      part)
            self._resident, self._carried = split_donated(
                over.grown[held](self.variables, joined(self._resident, self._carried)))
        self.model, self._over = over.model, over
        self._movers.update(over.movers)
        self._ready = {size: larger for size, larger in self._ready.items() if size > part}
        self._agreed_ready = bool(self._ready)

    def _taken_over(self, part: int) -> PoolPrograms:
        """The programs over a pool of `part` pages a group: those compiled before it grew (`prepare`,
        `_compile_ahead`, waited for where they still compile), else compiled here."""
        if part in self._ready:
            return self._ready[part]
        if self._ahead is not None:
            (size, thread, compiled), self._ahead = self._ahead, None
            thread.join()
            if size == part:
                return compiled.result()
        assert isinstance(self.rows, PagedRows)
        return self._compiled_over(part, self._foreseen_calls(), {self.rows.pages[0].count: self._over})

    def _compile_ahead(self, part: int) -> None:
        """Compile what the server runs over a pool of `part` pages a group behind its steps, on a thread of
        its own (`compiled_behind`), for the calls it has made (`_foreseen_calls`), so the pool grows to it
        with no step waiting. Every process starts it at one step, and its agreements are a stream of their
        own."""
        assert isinstance(self.rows, PagedRows)
        compiling = functools.partial(self._compiled_over, part, self._foreseen_calls(),
                                      {self.rows.pages[0].count: self._over})
        thread, compiled = compiled_behind(self._context, compiling, name="serving-pool-ahead",
                                           stream=self._stream)
        compiled.add_done_callback(lambda ended: ended.exception() is None or _log.warning(
            "a server's pool of %d pages a group did not compile behind its steps; its rows draw on in the "
            "pool it has", part, exc_info=ended.exception()))
        self._ahead = part, thread, compiled

    def _foreseen_calls(self) -> list[tuple[Placement, Admission | None]]:
        """The calls the server has made, and the decoding steps its rows come to over a larger pool: at the
        reach their slots take now (`_extent`), at the one past it, and at every slot."""
        reach = self._reached(self._extent)
        further = None if reach is None else self._reached(reach + 1)
        return [*self._calls.values(), *((dataclasses.replace(self.rows.placement, reach=reach), None)
                                         for reach in dict.fromkeys((None, reach, further)))]

    def _foreseen(self) -> int:
        """The size to compile behind the steps now, by a group's pages, 0 for none: where a waiting request
        lacks pages the size that holds it, and else the next one once a group's rows hold half its part, a
        size's own lead over the next, as each doubles the one before it."""
        rows = self.rows
        if (not isinstance(rows, PagedRows) or self._ahead is not None or self._ready
                or rows.pages[0].count >= rows.most):
            return 0
        if rows.short:
            return self._wanted(rows.short)
        return self._wanted(1) if any(2 * pages.available < pages.count for pages in rows.pages) else 0

    @property
    def _grows(self) -> bool:
        """Whether the pool may grow with no step waiting on a compile: a larger one's programs ready here, or
        over several processes, which take each step's choices together, on every one as the last step
        agreed."""
        return self._agreed_ready if self.pooled else self._larger_ready()

    def _larger_ready(self) -> bool:
        """Whether this process holds a larger pool's programs compiled: none where the compile behind its
        steps failed, whose failure a row that cannot draw on without them raises (`_taken_over`)."""
        if self._ready:
            return True
        compiled = None if self._ahead is None else self._ahead[2]
        return compiled is not None and compiled.done() and compiled.exception() is None

    def _wanted(self, short: int, held: int | None = None) -> int:
        """The pages a group's part of a growing pool holds to take on `short` more than `held`, its own where
        None: doubled until it does, so a pool grows a handful of times over a server's life, at most its most
        (`PagedRows.most`)."""
        assert isinstance(self.rows, PagedRows)
        held = wanted = self.rows.pages[0].count if held is None else held
        while wanted < held + short and wanted < self.rows.most:
            wanted *= 2
        return min(wanted, self.rows.most)

    def _preempted(self, slot: int, row: Row, retired: list[int]) -> None:
        """Preempt `row` from `slot`, so a row seated before it in a pool at its most takes its pages: they go
        back (`PagedRows.release`), its slot held until the call in flight there is read (`_retiring`) and
        stopped before the next (`_stopped`), as a withdrawn row's; the row heads the queue again, its prompt
        its request's and every draw read so far, which it prefills again (from a prefix cache's pages where
        they are kept) and draws on from, at its step, with its key, history and grammar where they were
        (`Admission.steps`). The draws the call in flight makes there no row reads; the row draws them
        again, a reload since its seat its prefill's weights."""
        del self._rows[slot]
        self.rows.release(row)
        asked = len(row.asked)
        # Every draw its cache held: a speculative row's last, which its next block feeds first, waits unfed
        # again (`Row.unfed`), as prefilling it would draw the block's first token from its logits.
        drawn = np.asarray(row.tokens[:len(row.tokens) - (row.unfed >= 0)], row.prompt.dtype)
        row.prompt = np.concatenate([row.prompt[:asked], drawn])
        row.groups = {name: np.pad(held[:asked], (0, len(drawn)), constant_values=-1)
                      for name, held in row.groups.items()}
        row.resumed = len(drawn)
        row.pages, row.prefilled, row.held, row.due, row.synced = [], 0, 0, 0, 0
        row.restore, row.snapshots = None, ()
        self._retiring.add(slot)
        retired.append(slot)
        self._waiting.returned(row)
        self.preempted += 1

    def _retired(self) -> list[int]:
        """Retire each request withdrawn while it ran (`cancel`), every continuation of it at once: each of
        its seated rows leaves its slot, held unseated until the draws a call in flight made there are read
        (`_retiring`), its pages back (`release`); each still waiting leaves the queue, holding none yet; its
        ticket settled with `CancelledError`. The slots its rows left, which no call after drives (`step`)."""
        with self._withdrawal:
            withdrawn, self._withdrawing = self._withdrawing, set()
        if not withdrawn:
            return []
        left = [slot for slot, row in self._rows.items() if row.ticket in withdrawn]
        for slot in left:
            self.rows.release(self._rows.pop(slot))
            self._retiring.add(slot)
        self._waiting.withdrawn(lambda row: row.ticket in withdrawn)
        for ticket in withdrawn:
            self._gathering.pop(ticket, None)
            # One whose rows all finished before the step read its withdrawal keeps its generation.
            if not ticket.done():
                settled(ticket, CancelledError("the request was withdrawn while it ran"))
        return left

    def _admitted_width(self, longest: int) -> int:
        """The width an admission whose widest piece holds `longest` tokens is padded to."""
        # The capacity is whole tiles, not a bucket, so a piece's width bucket can pass it.
        width = min(shape_bucket(longest, 64), self.capacity)
        chunk = self.rows.chunk
        return min(width, chunk) if chunk is not None and longest <= chunk else width

    def _admit(self, pending: list[list[tuple[int, Row]]], waiting_most: int, longest: int,
               grouped: list[str]) -> Admission | None:
        """This step's admission of the `pending` pieces (`_seated`), at the shape every process agreed
        on: `waiting_most` rows a group, a piece `longest` tokens wide at most, carrying the group
        fields some process's pieces carry (`grouped`). The admission's rows come group by group, as the
        slots do, and each names its slot within its group."""
        if not waiting_most:
            return None
        size, share = self.slots // self.groups, self.admission // self.groups
        ends = {slot: self._piece_end(row) for waiting in pending for slot, row in waiting}
        # Padded to the fewest rows that hold every group's pieces, not to the
        # whole admission: a request arriving alone prefills one row.
        share = admission_share(waiting_most, share)
        # This process's rows of the admission, its groups' in order (`_local_groups`).
        chosen = [(position * share + index, slot, row) for position, group in enumerate(self._local)
                  for index, (slot, row) in enumerate(pending[group])]
        width = self._admitted_width(longest)
        count, capacity = share * len(self._local), self.capacity
        tokens = np.zeros((count, width), np.int32)
        valid = np.zeros((count, width), bool)
        slots = np.full((count,), size, np.int32)
        budgets = np.zeros((count,), np.int32)
        empty_key = np.zeros(_key_data(self.prng).shape, _key_data(self.prng).dtype)
        keys: list[jax.Array | np.ndarray] = [empty_key] * count
        seeds = np.zeros((count,), np.int64)
        seeded = np.zeros((count,), bool)
        folds = np.zeros((count,), np.int32)
        continuations = np.zeros((count,), np.int32)
        tables = np.zeros((count, self.rows.width), np.int32)
        cursors = np.zeros((count,), np.int32)
        final = np.zeros((count,), bool)
        history = np.zeros((count, capacity), np.int32)
        history_valid = np.zeros((count, capacity), bool)
        adapters = np.full((count,), -1, np.int32)
        # A row of no count of its own runs every pass of a looped model's (`Slots.passes`).
        loop = self.model.loop if isinstance(self.model, Looped) else None
        passes = np.full((count,), 0 if loop is None else loop.steps, np.int32)
        # A preempted row draws on from its draws (`_preempted`), its grammar where they left it.
        steps = np.zeros((count,), np.int32)
        automatons = np.zeros((count,), np.int32)
        unfed = np.full((count,), -1, np.int32)
        cross = self.cross
        # Every piece carries its row's context, so a row continuing over a former occupant's slot,
        # or after shared prefix pages, reads its own; a row without one reads none.
        context_length, features, dtype = (0, 0, np.float32) if cross is None else (
            cross[0].context_length, cross[1], cross[2])
        contexts = np.zeros((count, context_length, features), dtype)
        context_lengths = np.zeros((count,), np.int32)
        # A group field goes in where an admitted row carries it: prompts without groups keep the causal call.
        pieces = {name: np.full((count, width), -1, np.int32) for name in grouped}
        for index, slot, row in chosen:
            piece = row.prompt[row.prefilled:ends[slot]]
            tokens[index, width - len(piece):] = piece
            valid[index, width - len(piece):] = True
            for name, held in row.groups.items():
                pieces[name][index, width - len(piece):] = held[row.prefilled:row.prefilled + len(piece)]
            slots[index], budgets[index], folds[index] = slot % size, row.budget, row.fold
            continuations[index] = row.continuation
            if isinstance(row.seed, int):
                seeds[index], seeded[index] = row.seed, True
            else:
                keys[index] = row.seed
            table = self.rows.table(row)
            tables[index, :len(table)] = table
            # The admission writes the row's table whole.
            row.synced = len(table)
            cursors[index] = row.prefilled
            row.prefilled += len(piece)
            self._book_capture(slot, row)
            final[index] = row.prefilled == len(row.prompt)
            # Its history its prompt and every draw, a waiting one's last (`Row.unfed`) among them.
            held = row.prompt if row.unfed < 0 else np.append(row.prompt, row.unfed)
            history[index, capacity - len(held):] = held
            history_valid[index, capacity - len(held):] = True
            steps[index], unfed[index] = row.resumed + (row.unfed >= 0), row.unfed
            if final[index] and row.resumed and self.grammar is not None:
                automatons[index] = self._automaton(row.tokens)
            adapters[index] = row.adapter
            if row.passes is not None:
                passes[index] = row.passes
            if cross is not None and row.context is not None:
                contexts[index, :len(row.context)] = row.context
                context_lengths[index] = len(row.context)
            if final[index]:
                self.rows.prefilled(row)
        # The admission's arrays placed by name, each payload declared once: its inputs, their fields and
        # conditioning, and each row's own.
        inputs = self._named({"tokens": tokens, **({} if cross is None else {
            CONTEXT: contexts, CONTEXT_LENGTHS: context_lengths})})
        fields = self._named({VALIDITY_FIELD: valid, **pieces})
        rows = self._named({"slots": slots, "budgets": budgets,
                            "keys": _row_keys(tuple(keys), seeds, seeded, folds, continuations, self.prng),
                            "tables": tables, "cursors": cursors, "final": final, "history": history,
                            "history_valid": history_valid, "adapters": adapters, "passes": passes,
                            "steps": steps, "automatons": automatons, "pending": unfed})
        tokens_placed = inputs.pop("tokens")
        return Admission(ModelInputs(tokens_placed, fields, inputs), **rows, prefilled=None)

    @functools.cached_property
    def _grammar_tables(self) -> tuple[np.ndarray, np.ndarray]:
        """The grammar's automaton on the host (`Grammar.transitions`, `classes`), read once, the first time a
        preempted row's state is found again (`_automaton`)."""
        assert self.grammar is not None
        return (np.asarray(jax.device_get(self.grammar.transitions)),
                np.asarray(jax.device_get(self.grammar.classes)))

    def _automaton(self, tokens: Sequence[int]) -> int:
        """The grammar's state after `tokens` from its start, as the device's draws left it
        (`Grammar.advanced`): a preempted row's, which draws on from it."""
        transitions, classes = self._grammar_tables
        state = 0
        for token in tokens:
            state = int(transitions[state, classes[token]])
        return state

    def _named(self, local: Mapping[str, np.ndarray | jax.Array]) -> dict[str, jax.Array]:
        """`local`'s arrays placed as an admission's are (`_placed`), by their names."""
        return dict(zip(local, self._placed(list(local.values())), strict=True))

    def _placed(self, local: list) -> list[jax.Array]:
        """This process's rows of an admission's arrays placed as the admission is (`_admitted`): every row
        where one process holds the mesh, and on a mesh over several, the admission's global arrays made
        of each process's rows."""
        if not self.pooled:
            return jax.device_put(local, self._admitted)
        assert self._admitted is not None, "a server over several processes is on a mesh"
        return [jax.make_array_from_process_local_data(self._admitted, np.asarray(leaf)) for leaf in local]

    def _settle(self) -> None:
        """Read the previous call's draws into their rows, iteration by
        iteration and each iteration's tokens in order (one a token a step, a
        speculative block's kept slots); resolve the rows that ended at the
        iteration's last. Each row that drew holds the slots of its prompt and
        every draw read (one a token past its cache's own, which a next call may
        feed) and at most what the call in flight writes (`Row.held`): a
        speculative block's rejected proposals hold none, the next call writing
        over them (row 19309: held grew by every call's whole block)."""
        if self._pending is None:
            return
        error, draws = jax.tree.map(_held_here, self._pending)
        self._pending = None
        try:
            error.throw()
        except BaseException as failure:
            self.fail(failure)
            raise
        now = time.perf_counter()
        drew: dict[int, Row] = {}
        for step in range(draws.drawn.shape[0]):
            for slot, row in list(self._rows.items()):
                kept = np.flatnonzero(draws.drawn[step, slot])
                if not len(kept):
                    continue
                if row.ticket.first is None:
                    row.ticket.first = now
                row.tokens.extend(int(token) for token in draws.token[step, slot, kept])
                row.unfed = row.tokens[-1] if draws.pending is not None and draws.pending[step, slot] else -1
                row.behavior.extend(float(value) for value in draws.behavior[step, slot, kept])
                row.raw.extend(float(value) for value in draws.raw[step, slot, kept])
                if draws.head_ids is not None:
                    row.head_ids.extend(draws.head_ids[step, slot, kept])
                    row.head_log_probs.extend(draws.head_log_probs[step, slot, kept])
                drew[slot] = row
                if draws.stopped[step, slot] or len(row.tokens) >= row.budget:
                    del self._rows[slot]
                    self._kept_history(slot, row)
                    self.rows.release(row)
                    del drew[slot]
                    _streamed(row)
                    self._finish(row, terminated=bool(draws.ended[step, slot]))
        for row in drew.values():
            row.held = min(row.held, len(row.asked) + len(row.tokens) + self.written)
            _streamed(row)

    def _kept_history(self, slot: int, row: Row) -> None:
        """A finished row's history named for a later prompt that continues it (`PagedRows.finished`): its
        prompt and every draw its cache holds, every one but its last, which no step fed (a stopped row
        feeds nothing more, `Slots`); and its state there booked for the next call to keep, its slot held
        until then."""
        history = np.concatenate([row.asked, np.asarray(row.tokens[:-1], row.prompt.dtype)])
        entry = self.rows.finished(row, history)
        if entry is not None:
            # The stopped slot is fed nothing more; seated again once the next step has kept its state.
            self._captures = _without(self._captures, entry)
            self._finished = [*_without(self._finished, entry), (slot, entry)]
            self._holding.add(slot)

    def fail(self, failure: BaseException) -> None:
        """Stop after `failure`: every waiting and running request settles with it, and a later
        submission or step is refused."""
        waiting = self._waiting.failed(failure, *self._rows.values())
        self._rows.clear()
        self._gathering.clear()
        # A request cancelled while it waited whose first dropped continuation told its ticket so is done;
        # one never seated is told now (`settled`), each ticket once, its continuations sharing it.
        told = set(self._dropped)
        self._dropped.clear()
        for ticket in dict.fromkeys(row.ticket for row in waiting):
            # One settled already (a withdrawn request's, `_retired`) keeps its outcome; a cancelled one's
            # waiters are told (`settled`).
            if ticket not in told and not (ticket.done() and not ticket.cancelled()):
                settled(ticket, failure)

    def _finish(self, row: Row, *, terminated: bool) -> None:
        budget = row.budget
        drawn = np.full((1, budget), self.pad_id, np.int32)
        behavior = np.zeros((1, budget), np.float32)
        raw = np.zeros((1, budget), np.float32)
        count = len(row.tokens)
        drawn[0, :count] = row.tokens
        behavior[0, :count] = row.behavior
        raw[0, :count] = row.raw
        heads = {}
        if self.sampling.head:
            # Each drawn slot's head, a slot past the row's draws none (`strategies.Head`).
            ids = np.full((1, budget, self.sampling.head), -1, np.int32)
            log_probs = np.full((1, budget, self.sampling.head), -np.inf, np.float32)
            # As arrays of the head's width: a row of no draws (a zero budget) holds none, its slots -1, -inf.
            shape = (count, self.sampling.head)
            ids[0, :count] = np.asarray(row.head_ids, np.int32).reshape(shape)
            log_probs[0, :count] = np.asarray(row.head_log_probs, np.float32).reshape(shape)
            heads = {"head_ids": ids, "head_log_probs": log_probs}
        generation = Generation(np.concatenate([row.asked[None], drawn], axis=1),
                                np.array([count], np.int32), np.array([terminated]), behavior, raw, rows=1,
                                decoder=self._decoder, **heads)
        held = self._gathering.setdefault(row.ticket, {})
        held[row.continuation] = generation
        if len(held) < self.n:
            return
        del self._gathering[row.ticket]
        row.ticket.finished = time.perf_counter()
        # The continuations' rows in order, each declared leaf of theirs joined (`Generation`'s pytree).
        settled(row.ticket, jax.tree.map(lambda *leaves: np.concatenate(leaves),
                                         *(held[continuation] for continuation in range(self.n)))
                .replace(rows=self.n))

    @functools.cached_property
    def _decoder(self) -> Callable[[ArrayLike, ArrayLike, int], tuple[str, ...]] | None:
        """A generation's text decoder, one for the server, so its continuations' generations join."""
        return None if self.processor is None else functools.partial(decoded_rows, self.processor)


def _counted(n: int) -> int:
    """`n`, a request's count of continuations, refused where it is no positive integer."""
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer number of continuations")
    return n


def _streamed(row: Row) -> None:
    """A row's tokens so far to its ticket's readers (`Ticket.tokens`): a request's first continuation's,
    which alone it streams."""
    if row.continuation == 0:
        row.ticket._drew(row.tokens)


def _local_groups(rows: NamedSharding | None, slots: int, groups: int) -> tuple[int, ...]:
    """The groups of a server's slots on this process's devices, in order: every group without a mesh or
    on one within one process; on a mesh over several, those its devices hold, each group's devices all
    one process's, which alone seats and reads its rows. A mesh splitting a group's devices over
    processes (a tensor axis across them) is refused: two processes would write the group's slots
    apart."""
    if rows is None or rows.is_fully_addressable:
        return tuple(range(groups))
    size = slots // groups
    owners: dict[int, set[int]] = {}
    for device, index in rows.devices_indices_map((slots,)).items():
        owners.setdefault((index[0].start or 0) // size, set()).add(device.process_index)
    if any(len(held) > 1 for held in owners.values()):
        raise ValueError("a server's group of rows is seated and read by one process, and this mesh "
                         "splits a group's devices over several: lay the processes along the batch axes")
    return tuple(sorted(group for group, held in owners.items() if held == {jax.process_index()}))


def _held_here(leaf: jax.Array) -> np.ndarray:
    """`leaf` on the host, the parts this process's devices hold filled in where its mesh spans several
    processes: a step's draws are read by the process whose rows drew them."""
    if leaf.is_fully_addressable:
        return np.asarray(jax.device_get(leaf))
    held = np.zeros(leaf.shape, leaf.dtype)
    for shard in leaf.addressable_shards:
        held[shard.index] = np.asarray(shard.data)
    return held


def _reuses_prefixes(model: nn.Module, kv_cache: KVCache | None, strategy: Strategy,
                     prefill_mesh: Mesh | None) -> bool:
    """Whether a server keeps a prefix cache it was not told to keep or not (`from_task`'s `prefix_cache`):
    where its layout pages (the model's own, or `kv_cache`), its rows sample a token a step on its own mesh,
    and serving it paged with a reused prefix computes what the model computes (`_unserved_modes`)."""
    layout = kv_cache if kv_cache is not None else model.kv_cache if isinstance(model, Layered) else None
    return (layout is not None and layout.page_size is not None and isinstance(strategy, Sample)
            and prefill_mesh is None and _unserved_modes(model, paged=True, prefix=True) is None)


def _laid(task: TextGeneration, cache: ServedCache | None, capacity: int, strategy: Strategy,
          prefill_mesh: Mesh | None, chunk: int | None = None) -> KVCache | None:
    """The layout a server lays its rows' cache in for `from_task`'s `cache`, None for a model of no
    layout, whose rows are whole: for None the model's own, its rows paged at `PAGE_SIZE` where it pages
    none and pages hold its rows (`_pages_itself`), each row taking its pages as it draws, so a short
    request holds a short row; for `DenseKV` the model's own unpaged, each
    row's cache whole; for `PagedKV` the model's own in pages of its `page_size` (the model's own, else
    `PAGE_SIZE`), its pool of `pages` (the model's own where its pages are the model's); and for
    `PagedKV.shared` over a model that pages none, those pages only where they pay (`_pages_pay`: a prefix
    cache kept, rows held in whole pages, at least the measured crossover's capacity), so requests over one
    prompt prefill it once (rows 5374, 5375, 7420), the model's own unpaged elsewhere. A layout either names
    (`layout`) is laid in place of the model's, exactly: its format, its offload, a paged one's page size
    (`PAGE_SIZE` where it names none) and pool."""
    model = task.model
    own = model.kv_cache if isinstance(model, Layered) else None
    if cache is None:
        if own is None or own.page_size is not None:
            return own
        paged = dataclasses.replace(own, page_size=PAGE_SIZE, pages=None, groups=1)
        return paged if _pages_itself(task, paged, capacity, strategy, prefill_mesh) else own
    if isinstance(cache, DenseKV):
        laid = own if cache.layout is None else cache.layout
        return None if laid is None else unpaged(laid)
    if cache.layout is None:
        if own is None and cache.shared:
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
    if not cache.shared or base.page_size is not None:
        return paged
    measured = _measured(cache, base, chunk)
    pays = _pages_pay(model, paged, capacity, strategy, prefill_mesh, measured=measured)
    return paged if pays else unpaged(base)


def _measured(cache: ServedCache | None, base: KVCache | None, chunk: int | None = None) -> bool:
    """Whether shared pages over `base` (`PagedKV.shared`) are chosen over whole rows by the measured
    crossover (`SHARED_PAGES_FROM`): where pages are the server's own choice, not a layout's (`base`'s own
    pages, the model's or the cache's) nor a requirement the caller states, a prefix cache it names
    (`prefix_cache`), pages it offloads (`host_pages`) or a prompt prefilled in pieces (`chunk`), which
    whole rows prefill only in a mixed admitting step a model or a mesh's row groups may refuse: each holds
    at any capacity as before the crossover (rows 13278, 13539). One policy `_laid` and `served_layout`
    read."""
    stated = isinstance(cache, PagedKV) and (cache.prefix_cache is not None or cache.host_pages > 0)
    return not stated and chunk is None and (base is None or base.page_size is None)


SHARED_PAGES_FROM = 2048
"""The row capacity from which a server pages its rows by itself (`PagedKV.shared`), where neither its
caller (a stated prefix cache or host pages) nor the model's layout chooses pages (`_measured`): its
measured workload's crossover (row 7420). Groups of samples sharing a prompt ran slower paged than whole at
short prompts and faster from about this length; over prompts no two of which share, pages drew fewer
output tokens a second at short prompts and, at this length, more or fewer by device and slots. A heuristic
of that workload: matched sweeps by device, concurrency, context and sharing would place it better."""


def _pages_pay(model: nn.Module, paged: KVCache, capacity: int, strategy: Strategy,
               prefill_mesh: Mesh | None, *, measured: bool = True) -> bool:
    """Whether shared pages (`PagedKV.shared`) pay over whole rows of `capacity` slots: a server over
    `paged` keeps a prefix cache (`_reuses_prefixes`), the model's longest cache (`cache_ceiling`) holds a
    row in whole pages (`_holds`), and, where `measured` (pages chosen over whole rows, not a model's own),
    the row is at least the measured crossover's (`SHARED_PAGES_FROM`)."""
    return ((not measured or (type(capacity) is int and capacity >= SHARED_PAGES_FROM))
            and _holds(model, capacity, paged.page_size)
            and _reuses_prefixes(model, paged, strategy, prefill_mesh))


def _holds(model: nn.Module, capacity: int, page_size: int | None) -> bool:
    """Whether `model`'s longest cache (`cache_ceiling`) holds a row of `capacity` slots in whole pages of
    `page_size` (`_rounded`), which `_served_layout` refuses where it does not."""
    ceiling = cache_ceiling(model)
    return (ceiling is not None and type(capacity) is int and capacity > 0
            and _rounded(capacity, ceiling, page_size) >= capacity)


def _pages_itself(task: TextGeneration, paged: KVCache, capacity: int, strategy: Strategy,
                  prefill_mesh: Mesh | None) -> bool:
    """Whether a server pages its rows itself over `paged`, its model's own layout in pages, where its caller
    names no cache (`_laid`): its rows draw a token or a speculative block a step on its own mesh, a paged
    cache computes what the model computes (`_unserved_modes`), the model's longest cache holds a row in
    whole pages (`_holds`), the rows are at least the measured crossover's capacity (`SHARED_PAGES_FROM`,
    below which whole rows drew faster and held little), and the model keeps some leaf in pages
    (`_pages_some`)."""
    return (isinstance(strategy, Sample | Speculative) and prefill_mesh is None and type(capacity) is int
            and capacity >= SHARED_PAGES_FROM and _unserved_modes(task.model, paged=True) is None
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


def _served_plan(strategy: Strategy, chunk: int | None, prefix_cache: bool) -> Speculative | None:
    """The speculative blocks a server's rows draw (`Dense.plan`), or None where they sample a token a step
    (`Sample`); a beam search, and speculation where its rows cannot run it, refused by name. Speculative
    rows serve on a mesh as on one device: each block's device checks reach the next model call through
    a mixture's `shard_map` (jax-ml/jax#40907, fixed in the pinned jax)."""
    if not isinstance(strategy, Sample | Speculative):
        raise ValueError("a server runs the row-wise sampler or speculative blocks; a beam search is "
                         "batch-wide")
    if isinstance(strategy, Sample):
        return None
    if chunk is not None or prefix_cache:
        raise ValueError("speculative rows prefill each prompt whole, its drafting state seeded by its "
                         "own prefill; serve without chunk and prefix_cache")
    return strategy


def _on_mesh(variables: Variables, mesh: Mesh) -> Variables:
    """`variables` placed on `mesh` as they lie on their own, each leaf's partition spec kept: a copy of a
    server's weights on its prefill mesh. A leaf on one device is replicated."""
    return _moved(variables, lambda leaf: NamedSharding(
        mesh, leaf.sharding.spec if isinstance(leaf.sharding, NamedSharding) else P()),
        phase="weights to the prefill mesh")


def _moved[T](tree: T, sharding: jax.sharding.Sharding | Callable[[jax.Array], jax.sharding.Sharding], *,
              phase: str) -> T:
    """`tree` placed by `sharding`, one for every leaf or each leaf's, a leaf placed so already as it is:
    where JAX moves it between the device sets (`jax.device_put`, every array within this process's
    devices); between meshes over several processes, each leaf gathered to every process's host
    (`collective_host`, every process calling it) and each process's shards made of it. JAX moves some
    such arrays directly (matching shard layouts over a supported transport); this gather serves every
    placement until a two-slice witness qualifies that arm."""
    leaves, structure = jax.tree.flatten(tree)
    targets = [sharding if isinstance(sharding, jax.sharding.Sharding) else sharding(leaf) for leaf in leaves]
    # A leaf placed as its target is stays as it is: none of it moves, nor is gathered to every host. Every
    # process finds the same, its leaves' global placements its peers'.
    moving = [index for index, (leaf, target) in enumerate(zip(leaves, targets, strict=True))
              if not leaf.sharding.is_equivalent_to(target, leaf.ndim)]
    if not moving:
        return tree
    held, goals = [leaves[index] for index in moving], [targets[index] for index in moving]
    if all(leaf.is_fully_addressable and target.is_fully_addressable
           for leaf, target in zip(held, goals, strict=True)):
        moved = jax.device_put(held, goals)
    else:
        # Gathered under the mesh the leaves lie on, whatever mesh the caller traces under.
        source = next(leaf.sharding.mesh for leaf in held if isinstance(leaf.sharding, NamedSharding))
        assert isinstance(source, Mesh), "an array's placed sharding names a concrete mesh"
        with jax.set_mesh(source):
            home = collective_host(held, phase=phase)
        moved = [jax.make_array_from_callback(value.shape, target, lambda index, value=value: value[index])
                 for value, target in zip(home, goals, strict=True)]
    placed = list(leaves)
    for index, leaf in zip(moving, moved, strict=True):
        placed[index] = leaf
    return jax.tree.unflatten(structure, placed)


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


def _served_rows(task: TextGeneration, cache: ServedCache | None, strategy: Strategy,
                 prefill_mesh: Mesh | None, chunk: int | None, slots: int, capacity: int, groups: int,
                 decode_steps: int) -> tuple[nn.Module, Rows, int]:
    """The task's model sized to the cache `Server.from_task` serves it over (`_laid`), the host side of
    its rows (`_cache_rows`) and the capacity rounded to whole tiles and pages: a paged cache's prefix cache
    as it names it, none where the server pages its rows itself, for their memory alone, a caller naming one
    where its requests share."""
    layout = _laid(task, cache, capacity, strategy, prefill_mesh, chunk)
    own = task.model.kv_cache if isinstance(task.model, Layered) else None
    kept = cache if isinstance(cache, PagedKV) else PagedKV(prefix_cache=False if layout != own else None)
    prefix_cache = (_reuses_prefixes(task.model, layout, strategy, prefill_mesh)
                    if kept.prefix_cache is None else kept.prefix_cache)
    plan = _served_plan(strategy, chunk, prefix_cache)
    if chunk is not None and (type(chunk) is not int or chunk < 1):
        raise ValueError("chunk must be a positive number of prompt tokens per piece")
    model, layout, rounded = _served_layout(task.model, layout, capacity)
    model, rows = _cache_rows(cache_sized(model, rounded), layout, slots, rounded, groups, chunk,
                              prefix_cache, kept.prefix_states, kept.prefix_state_every, kept.host_pages,
                              ahead=call_writes(decode_steps, plan, admitting=True))
    if plan is not None:
        # A block's rejected keys lie past its row's committed cursor, in its own pages as in its own row,
        # which its next block writes again (`kv_cache.committed`).
        rows.placement = dataclasses.replace(rows.placement, plan=plan)
    return model, rows, rounded


def _cache_rows(model: nn.Module, layout: KVCache, slots: int, capacity: int, groups: int, chunk: int | None,
                prefix_cache: bool, states: int | None, every: int | None,
                host: int = 0, *, ahead: int = 0) -> tuple[nn.Module, Rows]:
    """The model over its cache's layout, its pages pooled for `slots` rows of `capacity` slots in `groups`
    where it pages, and the rows' host side (`Server.from_task`'s arguments, `ahead` the slots past its
    prompt the call seating a row writes, `call_writes`). A
    pool its layout names no pages of starts at every row's `SHARED_PAGES_FROM` slots, what whole rows short
    of the crossover hold, and grows with the pages its rows take (`Server._grow_pool`) to every row's whole
    capacity, which it never needs past; a pool of named pages holds those."""
    if host and not prefix_cache:
        raise ValueError("a host tier keeps a prefix cache's pages; serve with "
                         "cache=PagedKV(prefix_cache=True)")
    if host % groups:
        raise ValueError(f"host_pages ({host}) split over the {groups} groups the mesh splits rows into")
    if layout.page_size is None:
        if prefix_cache:
            raise ValueError("prefix caching runs over a paged cache; serve with cache=PagedKV()")
        return model, DenseRows(groups, chunk)
    width, rows = capacity // layout.page_size, slots // groups
    # Each group's part: its rows' every page at most, those its rows reach at the crossover to begin.
    if layout.pages is None:
        most = rows * width
        part = min(most, rows * -(-min(capacity, SHARED_PAGES_FROM) // layout.page_size))
    else:
        most = part = layout.pages // groups
        if part * groups != layout.pages or not part:
            raise ValueError(f"pages ({layout.pages}) split over the {groups} groups the mesh splits rows "
                             "into, each holding one at least")
    pages = [Pages(part, layout.page_size, prefix_cache=prefix_cache, host=host // groups)
             for _ in range(groups)]
    # Only a model that declares its layout has a paged one; the default pages nothing. Each part lays its
    # pages and the null page every unassigned table entry names (`Pages.pool`).
    assert isinstance(model, Layered)
    model = model.with_kv_cache(dataclasses.replace(layout, pages=pages[0].pool * groups, groups=groups))
    return model, PagedRows(pages, chunk, width,
                            states=rows if states is None else states, every=every, ahead=ahead, most=most)


def _without(pairs: list[tuple[int, int]], entry: int) -> list[tuple[int, int]]:
    """`pairs` (slot, entry) but any keeping `entry`, which a later booking keeps instead."""
    return [(slot, kept) for slot, kept in pairs if kept != entry]


def _padded(pairs: Sequence[tuple[int, int]], count: int, dropped: int) -> tuple[np.ndarray, np.ndarray]:
    """`pairs`' two columns, (slot, entry) each, padded to `count` rows, so one program serves every step:
    column `dropped`'s padding lies past every row (`DROPPED`), where the write drops it, the other's is 0."""
    columns = np.zeros((2, count), np.int32)
    columns[dropped] = DROPPED
    columns[:, :len(pairs)] = np.asarray(pairs, np.int32).T
    return columns[0], columns[1]


def _nothing() -> None:
    """No engine to wake."""
