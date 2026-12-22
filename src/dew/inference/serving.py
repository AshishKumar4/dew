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
admitting step is one forward over every token it runs: each row's last draw,
or the speculative block it verifies, and the admitted prompts, laid out in one
row (`dew.nn.inputs.Admitted`), so the projections read their weights once.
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
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError, Future
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.experimental import checkify
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax.typing import ArrayLike

from dew import _cache
from dew._coordination import agreed_reads
from dew._devices import device_memory
from dew._hashing import array_fingerprint
from dew._records import JSON
from dew.batch import COORDINATES_FIELD, POSITIONS_FIELD, VALIDITY_FIELD, Variables
from dew.collective import collective_host, pinned_get
from dew.distributed.held_rows import HeldRows
from dew.distributed.placement import placed_bytes
from dew.inference.engine import (
    Waiting,
    checked,
    compiled_behind,
    laid_formats,
    normalized,
    reloaded,
    settled,
    zero_padded,
)
from dew.inference.pages import laid
from dew.inference.prefix_store import Kind, Opening, next_read, store_identity
from dew.inference.serving_apart import PrefillMesh
from dew.inference.serving_caches import (
    SHARED_PAGES_FROM,
    DenseKV as DenseKV,
    PagedKV as PagedKV,
    ServedCache,
    served_rows,
    unserved_modes,
)
from dew.inference.serving_kernel import (
    Admission,
    AdmittedSize,
    Bindings,
    Call,
    Dispatched,
    Draws,
    Formats,
    Piece,
    Placement,
    PoolPrograms,
    Slots,
    StateTypes,
    admitted_types,
    compiled_for,
    contiguous_paths,
    decode_programs,
    entry_programs,
    entry_shapes,
    grown_program,
    joined,
    lending_program,
    mixed_refusal,
    opened,
    opened_in,
    page_programs,
    page_shapes,
    parameter_formats,
    prefix_rows,
    resident_formats,
    split_donated,
    state_programs,
    state_shapes,
    state_shardings,
    step_cost,
    table_program,
)
from dew.inference.serving_keys import key_data, no_rows, row_keys, row_seed
from dew.inference.serving_moves import (
    Places,
    abstract,
    held_by_all,
    held_here,
    keyed_on,
    local_groups,
    padded,
    row_groups,
    without,
)
from dew.inference.serving_requests import own_passes, request_context
from dew.inference.serving_room import (
    Fit,
    Terms,
    agreed_fits,
    cut_piece,
    fits_now,
    next_size,
    placed_after,
    shorter,
)
from dew.inference.serving_rows import (
    DenseRows,
    NextPiece,
    PagedRows,
    Row,
    RowField,
    Rows,
    Ticket,
    admission_counts,
    admission_of,
    call_writes,
    group_spans,
    piece_end,
    row_fields,
)
from dew.inference.tasks import Processor, TextGeneration, generation_budget, prepared_inputs, shape_bucket
from dew.interop.drawn import held_tables
from dew.layout import laid_coordinates, token_positions, token_validity
from dew.lora import adapter_names
from dew.mesh import batch_axes
from dew.nn.backbones.layer_names import restaged, stacked_by_stage, stage_count, stored_layers
from dew.nn.cross_attention import CrossBlocks
from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS, ModelInputs, host_token_rows, mesh_of
from dew.nn.kernels import generation
from dew.nn.kernels.options import Fetched, OuterProgram, compiler_options, shapes_of
from dew.nn.kv_cache import GROUPS, ROUNDING_KEYS, leaf_name, row_axis
from dew.nn.numerics import Numerics
from dew.nn.progress import END, Progress
from dew.nn.projections import pack_projections, packed_layout
from dew.nn.protocols import CrossAttending, Layered, Looped, ProjectionGroup, StagedStacks, WorksBySlot
from dew.nn.sharding import FORWARD, held_by_stage, placing, whole
from dew.nn.visibility import with_served_blocks
from dew.sampling.decoding import Finishing, LogitsTransform, StopStrings
from dew.sampling.guided import Grammar
from dew.sampling.strategies import Sample, opening_acceptance
from dew.sampling.text import Generation, Sampling, check_inputs, decoded_rows, refuse_closed_holes
from dew.telemetry.room import stated

Prompt = str | Sequence[int] | ArrayLike | ModelInputs
"""One request: text for the processor, one row of token ids, or one prepared row."""


_log = logging.getLogger(__name__)


LEAST_PIECE = 64
"""The narrowest width an admission's pieces are padded to, the least of `shape_bucket`'s a server takes."""


_POOLED_SERVERS = itertools.count()
"""The servers made over several processes, each made on every one, so its number is the same on each: what
names its stream of agreements (`agreeing_apart`)."""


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
        if (unserved := unserved_modes(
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
        self.transforms, self.stopping = transforms, stopping
        self.slots, self.capacity, self.admission = slots, capacity, admission
        self.default_budget, self.max_length = default_budget, max_length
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
        self._pending: tuple[checkify.Error, Draws | None] | None = None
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
        self._keyed_on = keyed_on(self._admitted)
        self._local = local_groups(self._admitted, slots, self.groups)
        """The groups of slots on this process's devices, which it seats and reads: every group on one
        process; on a mesh over several, each process its own, and every step agreed among them
        (`_agreed`)."""
        self.pooled = self._admitted is not None and not self._admitted.is_fully_addressable
        """Whether the server's mesh spans several processes, which step it together (`run`, `step`); an
        `Engine` steps a server of one process."""

        self.prefill_mesh, self._apart = prefill_mesh, None if prefill_mesh is None else PrefillMesh(
            prefill_mesh, self.mesh, self.variables, self._held_tables)
        """Where the prompts prefill, where that is a mesh of their own (`from_task`'s `prefill_mesh`)."""
        with self._context():
            self._hold_layout(model, variables)
            # The free slots' types beside their cache: an admission's prefill's (`_admitted_types`).
            shapes = jax.eval_shape(functools.partial(
                opened, model, pad_id=self.pad_id, slots=slots, capacity=capacity, plan=rows.placement.plan,
                impl=self.prng, types=(types := self._admitted_types())), variables)
            rows.check(shapes.decoder)
            self._read_leaves(rows, shapes.decoder.cache)
            # None selects the one mixed forward (`serving_kernel._mixed_forward`).
            self.mixed_refusal = ("its prompts prefill on a mesh of their own" if prefill_mesh is not None
                                  else mixed_refusal(model, shapes, rows.placement))
            """Why the admitting step prefills in a separate forward, or None when it runs one mixed forward.

            The mixed forward covers each row's last draw and the admitted
            prompts in one pass, so the projections read their weights once.
            """
            if self.mixed_refusal is None:
                rows.placement = dataclasses.replace(rows.placement, mixed=True)
            elif isinstance(rows, DenseRows) and rows.chunk is not None and self._apart is None:
                raise ValueError(f"chunked prefill over a dense cache runs in the mixed admitting step, "
                                 f"which this model cannot take: {self.mixed_refusal}")
            else:
                _log.info("the admitting step prefills in a forward of its own: %s", self.mixed_refusal)
            self._lay_weights()
            self._types = types
            from dew.nn.kernels import tuning_run

            self._tuned_picks = generation.triton_runs() or tuning_run._on_its_tpu()
            self._over = self._programs(model, shapes, self.variables)
            self._open()
            # Each run by its executable, as the steps are.
            self._movers: dict[str, Callable] = {
                name: Fetched(program) for name, program in self._mover_programs(self._over.formats).items()}
        self._grows_from_here()

    def _grows_from_here(self) -> None:
        """What a pool that grows holds beside its first size's programs."""
        self._ready: dict[int, PoolPrograms] = {}
        """What the server runs over each larger size of its pool, by a group's pages, compiled before the
        pool grows to it (`prepare`)."""
        self._ahead: tuple[int, threading.Thread, Future[PoolPrograms]] | None = None
        """The size compiling behind the steps, its thread and what it settles (`_compile_ahead`)."""
        self._behind: tuple[tuple[AdmittedSize | None, tuple[int, int]], Future[None]] | None = None
        """The step compiling behind the others, by an admitting one's size, None for a decoding one, and
        what it reads and feeds a row; and what it settles (`_call_ahead`)."""
        self._uncompiled: set[tuple[AdmittedSize | None, tuple[int, int]]] = set()
        """The steps that did not compile behind the others."""
        self._agreed_ready = False
        """Whether every process held a larger pool's programs ready as the last step agreed
        (`_larger_ready`)."""
        self._extent = 0
        """The most slots a row held once the last call ran, on any process (`_seated`'s `reach`)."""
        self._stream = f"serving-pool-ahead/{next(_POOLED_SERVERS)}" if self.pooled else None
        """The stream its compiles behind the steps agree in, over several processes (`_compile_ahead`)."""
        self._calls: dict[tuple[Placement, AdmittedSize | None], Call] = {}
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
        self._reaches = isinstance(rows, PagedRows) or (
            isinstance(self.model, WorksBySlot)
            and self.model.works_by_slot(drafting=rows.placement.plan is not None))
        """Whether a step computes less at a shorter reach (`Dense.reach`): a pool's rows read through their
        tables' first pages, and a dense row's where some layer's work runs over every slot it is handed
        (`MixerBase.works_by_slot`: an indexer's scores, a latent's expansion); a dense cache of keys alone
        reads each row to its cursor whatever its reach. A row drawing speculative blocks reaches the block
        its call writes (`written`)."""

    @property
    def written(self) -> int:
        """The slots a drawing row's call writes at most (`call_writes`), which its pages (`Row.due`) and its
        step's reach hold."""
        return call_writes(self.decode_steps, self.rows.placement.plan)

    def _programs(self, model: nn.Module, shapes: Slots, weights: Variables) -> PoolPrograms:
        """The programs the server's steps run over a state of `shapes`, `model`'s, and `weights`, arrays or
        their shapes: its layout-choosing decode step compiled (`resident_formats`), every other at its first
        call or before it (`_compiled_for`)."""
        offloaded = isinstance(model, Layered) and model.kv_cache.offloaded
        formats, chosen = resident_formats(
            model, weights, self.pad_id, self.rows.placement, self.decode_steps, shapes,
            state_shardings(self.mesh, shapes, offloaded=offloaded), self._admitted, self.transforms,
            self.stopping, self.grammar, self.progress, self.sampling.head, pooled=self.pooled,
            weights=self._weight_formats, bindings=self._bindings)
        step, admitting = (Dispatched(program, read_picks=self._tuned_picks, pooled=self.pooled,
                                      bindings=self._bindings, contiguous=self._contiguous)
                           for program in decode_programs(formats, self._admitted, compiler_options(),
                                                          weights=self._weight_formats))
        # The compile that chose the layout is the decoding step: compiling it again at the
        # formats would repeat the server's largest compile (`resident_formats`).
        return PoolPrograms(model, shapes_of(weights), formats, state_shapes(shapes, formats), chosen, step,
                            admitting, {}, {}, set(), {}, {},
                            None if self._apart is None else lending_program(formats))

    def _shapes_over(self, model: nn.Module, weights: Variables) -> Slots:
        """The shapes of the server's state over `model`'s cache and `weights` (`opened`)."""
        return jax.eval_shape(functools.partial(
            opened, model, pad_id=self.pad_id, slots=self.slots, capacity=self.capacity,
            plan=self.rows.placement.plan, impl=self.prng, types=self._types), weights)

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

    def _open(self, opening: Opening | None = None) -> None:
        """Open the cache in the formats the step reads it in (`opened_in`), every slot free, the store of row
        states beside it (`_keep_states`), and the prefix store under the weights served now, at `opening`
        where a reload found it before it took them."""
        self._resident, self._carried = split_donated(opened_in(self._over.formats)(
            self.model, self.variables, self.pad_id, self.slots, self.capacity, self.rows.placement.plan,
            self.prng, self._types))
        self._keep_states()
        self._released = False
        self._use_store(self._store_opening(self.variables, self.progress) if opening is None else opening)

    def _store_opening(self, variables: Variables, progress: Progress) -> Opening | None:
        """The prefix store's directory under `variables` at `progress`, which every process finds together
        before the server takes them, so one that opens none leaves the server as it was; None for no
        store."""
        rows = self.rows
        if not isinstance(rows, PagedRows) or (store := rows.pages[0].store) is None:
            return None
        shapes: dict[Kind, Variables] = {"page": page_shapes(self._resident, self._carried, 1)}
        if self._state_shapes is not None:
            shapes["state"] = entry_shapes(self._state_shapes, 1)
        prefilling = () if self.prefill_mesh is None else self.prefill_mesh.devices.flat
        identity = store_identity(self.model, variables, shapes, progress=progress, alone=not self.pooled,
                                  prng=self.prng if self.keyed else None, lookahead=rows.pages[0].lookahead,
                                  devices={*self._landing.device_set, *prefilling}, tables=self._held_tables)
        return self._agreed("the prefix store", lambda: store.opening(identity, shapes), lambda _: None)[0]

    def _use_store(self, opening: Opening | None) -> None:
        """Read and write the prefix store under `opening` from now on, whatever waiting requests read under
        the weights before."""
        if opening is not None:
            opening.store.use(opening)
            for row in list(self._waiting.queue):
                row.fetch = None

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
        self.variables = abstract(self.variables)
        if self._apart is not None:
            self._apart.variables = abstract(self._apart.variables)
        self._resident, self._carried = abstract(self._resident), abstract(self._carried)
        self._states = None
        self._places = {}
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

    def _keep_states(self) -> None:
        """Open the store of row states a shared prefix is read with, where the rows keep state beside
        their pages (`PagedRows.stateful`), and the host tiers' stores, every entry free: its slots and
        entries are padded to fixed sizes. The programs that move them are the server's
        (`_mover_programs`)."""
        self._states: Variables | None = None
        """What a prefix keeps of its row (`prefix_rows`), each leaf's slot axis holding the groups' `States`
        entries, placed as the slots are; None where rows keep none."""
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
        self._unseated: list[int] = []
        """The slots of the rows returned to the queue between two seatings (`_seated_again`, `_cut`),
        which the next one stops."""
        self._withdrawing: dict[Ticket, BaseException] = {}
        """The requests withdrawn while they ran, by what settles each: cancelled (`cancel`), or holding a
        piece no device has room to prefill (`_cut`). The next seating retires them (`_retired`)."""
        self._withdrawal = threading.Lock()
        rows = self.rows
        if isinstance(rows, PagedRows) and rows.stateful:
            entries = rows.states * self.groups

            def store(path, leaf):
                # Each entry where a slot's row is: a run's bank holds its layers first (`row_axis`).
                axis = row_axis(path)
                return jax.device_put(jnp.zeros((*leaf.shape[:axis], entries, *leaf.shape[axis + 1:]),
                                                leaf.dtype), leaf.sharding)

            self._states = jax.tree_util.tree_map_with_path(
                store, prefix_rows(joined(self._resident, self._carried).decoder))
        self._state_shapes = None if self._states is None else shapes_of(self._states)
        """The store's shapes, which its programs are made and compiled for: a step donates the store itself,
        which a compile beside it could read as it goes."""
        self._places: dict[Kind, Places] = {}
        """The host's side of the copies the pool's pages and the row states' entries make off the device and
        back (`_copied`); empty for whole rows."""
        if isinstance(rows, PagedRows):
            kinds: tuple[Kind, ...] = "page", "state"
            self._places = {kind: Places(kind, self.groups, self._local, rows.width, rows.pages[0].store)
                            for kind in kinds}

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
            if part.states is not None and part.states.offloads:
                movers["read_entries"], movers["written_entries"] = entry_programs(
                    self._state_shapes, self._admitted)
        if part.offloads:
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
        if self.rows.pages[0].offloads:
            share = self.rows.width
            held = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
                (self.groups, *leaf.shape), leaf.dtype, sharding=self._admitted),
                page_shapes(resident, carried, share))
            calls["read_pages"] = (resident, carried, places(self.groups * share))
            calls["written_pages"] = (resident, carried, places(self.groups, share), held)
        grown = places(self.slots * self.rows.needed(self.written), placed=self._admitted)
        calls["written_tables"] = (resident, carried, grown, grown, grown)
        return calls

    def _compiled_for(self, over: PoolPrograms, calls: Iterable[Call]) -> None:
        """Compile `over`'s steps for `calls` before any runs, and what makes and places the keys of each
        one's rows on this process (`_row_keys`)."""
        rows: set[int] = set()
        for call in calls:
            self._compiled(over, call)
            if call.admission is not None:
                rows.add(call.admission.slots.shape[0] // self.groups * len(self._local))
        for count in sorted(rows):
            self._row_keys(*no_rows(count, self.prng))

    def _compiled(self, over: PoolPrograms, call: Call) -> jax.stages.Compiled | None:
        """The executable `over`'s step of `call` runs, compiled where it is not yet; None for the step whose
        compile chose the state's layout."""
        placement, admission, size = call
        step = over.taken(placement, admission)
        if not isinstance(step, Dispatched):
            return None
        if size is not None and size.piece.continues and over.lent is not None:
            assert admission is not None
            over.lent.executable(*self._lending(size, admission), *over.state, admission.slots,
                                 admission.tables)
        executable, _ = step.prepared(*self._arguments(over, call))
        held = placement.reach or self.capacity, placement.width or self._block
        if size is not None:
            over.admits.setdefault(size, set()).add(held)
        elif not placement.counted:
            over.decodes.add(held)
        return executable

    def _arguments(self, over: PoolPrograms, call: Call) -> tuple:
        """What `over`'s step takes for `call`, all as shapes."""
        return (over.model, over.weights, self.pad_id, call.placement, self.decode_steps, *over.state,
                call.admission, self.transforms, self.stopping, self.grammar, self.progress,
                self.sampling.head)

    def _drained(self) -> None:
        """Wait for what compiles behind the steps (`_call_ahead`, `_compile_ahead`) and take it, every
        process alike, before the stepping thread compiles for calls to come (`prepare`): each process then
        holds the same programs, so none waits on a compile of a peer that already holds its own (row 19433:
        one read its program behind the steps where another began a pool-wide compile of it)."""
        if self._behind is not None:
            (chosen, compiled), self._behind = self._behind, None
            if compiled.exception() is not None:
                self._forgone(*chosen)
        if self._ahead is not None:
            (part, thread, larger), self._ahead = self._ahead, None
            thread.join()
            if larger.exception() is None:
                self._ready[part] = larger.result()

    def _forgone(self, size: AdmittedSize | None, held: tuple[int, int]) -> None:
        """Keep no program of the step that did not compile behind the others on some process, the decoding
        one or the admitting one of `size` that reads and feeds a row `held`, and try it there no more."""
        self._uncompiled.add((size, held))
        compiled = self._over.decodes if size is None else self._over.admits.get(size, set())
        if held in compiled:
            compiled.discard(held)
            call = (self._decoding_call(held) if size is None else self._admitting_calls({size: (held,)})[1])
            step = self._over.taken(call.placement, call.admission)
            assert isinstance(step, Dispatched)
            step.dropped(*self._arguments(self._over, call))

    def _compiled_over(self, part: int, calls: Iterable[Call],
                       smaller: Mapping[int, PoolPrograms]) -> PoolPrograms:
        """What the server runs over a pool of `part` pages a group, compiled for `calls`, its movers and the
        move onto it from each of the `smaller` sizes, by a group's pages, so a pool that grows to it compiles
        nothing. It reads what the server's steps leave as it is and no array of its state or weights, so it
        runs beside them."""
        assert isinstance(self.model, Layered)
        model = self.model.with_kv_cache(dataclasses.replace(
            self.model.kv_cache, pages=laid(part) * self.groups))
        weights = self._over.weights
        over = self._programs(model, self._shapes_over(model, weights), weights)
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
        return compiled_for(grown_program(over.formats), over.model, over.weights, self.pad_id,
                            self.slots, self.capacity, self.rows.placement.plan, self.prng, self._types,
                            self.groups, joined(*held.state))

    def prepare(self, prompts: Iterable[int | Prompt] = ()) -> None:
        """Compile now what serving would compile as it met it: the decoding step at every reach its rows'
        slots take (`Dense.reach`) and every width its blocks do (`Dense.width`), the admitting step for
        `prompts`, each a count of tokens or a prompt as `submit` takes it, at every number of them it seats a
        step (`_sized`), and both over every size the server's pool grows to (`PagedKV.pages`), with the moves
        between them. A served step of those then waits on no compile, however far its rows draw. What a step
        compiles for is a prompt's length and whether it carries image or block groups: name one of each that
        matters, a program each. A request with a count of passes of its own still compiles at its first step.
        Prefills on a mesh of their own compile too, and none runs. Serialize it with `step`, as `reload` is;
        over several processes every process prepares alike."""
        self._drained()
        named = [np.zeros(prompt, np.int32) if isinstance(prompt, (int, np.integer)) else prompt
                 for prompt in prompts]
        rows = [self._prepared(prompt, 0, 0, 0) for prompt in named]
        # Each prompt's pieces as serving would cut them in the room the devices have now, beside rows that
        # draw and beside none, whose step runs them alone.
        sizes: dict[AdmittedSize, set[tuple[int, int]]] = {}
        for alone in {False, self._iterates}:
            for size, held in self._admitted_sizes(
                    [(row, self._pieces(row, reused=self.reuses_prefixes, fitted=True, alone=alone))
                     for row in rows], self.admission).items():
                sizes.setdefault(size, set()).update(held)
        # As many rows as a step has room for, worked up to from one as a step does.
        fitting: list[AdmittedSize] = []
        for _, more in itertools.groupby(sorted(sizes, key=lambda size: (size[1:], size.rows)),
                                         key=lambda size: size[1:]):
            fits: list[AdmittedSize] = []
            for size in more:
                if self._fitting([size, *reversed(fits)])[0] != size:
                    break
                fits.append(size)
            fitting += fits
        admitting = self._admitting_calls({size: sizes[size] for size in fitting})
        with self._context():
            calls = [*(self._decoding_call((slots, fed)) for slots in self._buckets()
                       for fed in self._widths()), *admitting]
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

    def _buckets(self) -> list[int]:
        """The slots a step may read of each row, least first: each power of two its rows' extents take
        (`_reached`), then every slot."""
        found, reach = [], self._reached(1)
        while reach is not None:
            found.append(reach)
            reach = self._reached(reach + 1)
        return [*found, self.capacity]

    def _widths(self) -> list[int]:
        """The tokens a step's blocks feed a row, each as wide as some deepest row drafts (`_width`)."""
        return [self._block] if self._opening is None else sorted(
            {self._width(deepest) for deepest in range(1, self._block + 1)})

    def _admitted_sizes(self, rows: Collection[tuple[Row, Mapping[Piece, bool]]], most: int
                        ) -> dict[AdmittedSize, set[tuple[int, int]]]:
        """Every admitting step the prompts of `rows`, each with its pieces, come to where at most `most` of
        them are seated together, by what it reads and feeds a row at the slots its prompts' own reach
        (`_reached`): the one plan `prepare` and a pool compiled behind the steps (`_compile_ahead`) read.
        Each number of them a step seats (`admission_counts`), with the group fields each carries and those
        all do together, at rows' own counts of a loop's passes where one gives one, and those that end no
        prompt alone where they may run so (`Dense.alone`)."""
        share = self.admission // self.groups
        every = tuple(sorted({name for row, _ in rows for name in row.groups}))
        any_counted = any(row.passes is not None for row, _ in rows)
        counts = admission_counts(most, share)
        placement = self.rows.placement
        writes = call_writes(self.decode_steps, placement.plan, admitting=True, mixed=placement.mixed)
        pieces = {piece for _, held in rows for piece in held}
        sizes: dict[AdmittedSize, set[tuple[int, int]]] = {}
        for row, held in rows:
            reach = self._reached(len(row.prompt) + writes) or self.capacity
            fields, counted = {tuple(sorted(row.groups)), every}, {row.passes is not None, any_counted}
            # A piece beside a row's that goes on goes on with it, on a mesh of their own over as many slots.
            beside = {
                piece._replace(slots=self._slots(max(piece.slots, other.slots)), continues=True): unended
                for piece, unended in held.items() for other in pieces if other.continues}
            for (piece, unended), count, carried, own in itertools.product(
                    (*beside.items(), *held.items()), counts, fields, counted):
                for lone in {False, self._iterates and unended}:
                    sizes.setdefault(AdmittedSize(count, piece, carried, own, lone), set()).update(
                        (reach, fed) for fed in ([self._block] if lone else self._widths()))
        return sizes

    def _admitting_calls(self, sizes: Mapping[AdmittedSize, Iterable[tuple[int, int]]]) -> list[Call]:
        """The admitting steps of `sizes`: of each the one that reads every slot of its rows and feeds the
        plan's whole block, then those that read and feed them what `sizes` gives it."""
        shapes = {size: self._admission_shapes(size) for size in sizes}
        whole = self.capacity, self._block
        return [Call(self._admitting(size, held), shapes[size], size)
                for size, fewer in sizes.items() for held in (whole, *sorted({*fewer} - {whole}))]

    def _admission_shapes(self, size: AdmittedSize) -> Admission:
        """The shapes of an admission of `size` as a step takes it, its prefill on a mesh of its own, where
        the server runs one there, compiled and not run."""
        admission = self._blank(size.rows, size.piece.width, size.fields)
        if self._apart is None:
            return admission
        with self._context():
            return self._shaped_apart(admission, size)[0]

    def draft_price(self) -> float:
        """What each token of a speculative block past its first adds to a step, as a share of a step of one
        token a row: `Speculative.price` for a task served as this one is. Both steps of this server, its rows
        read to every slot, are priced as its devices' roofline takes them (`dew.telemetry.instrumentation.
        roofline`: a step held up by its weights' bytes pays little for another token, one held up by its
        FLOPs nearly all of a step), or by their FLOPs where the devices state no rates."""
        if self._block == 1:
            raise ValueError("a server whose rows sample a token a step drafts none to price; build it from "
                             "a task whose sampling's strategy is Speculative")
        over, costs = self._over, []
        with self._context():
            for tokens in (1, self._block):
                step = over.decoding
                assert isinstance(step, Dispatched)
                lowered = step.program.lower(
                    over.model, over.weights, self.pad_id, self._decoding((self.capacity, tokens)),
                    self.decode_steps, *over.state, None, self.transforms, self.stopping, self.grammar,
                    self.progress, self.sampling.head)
                costs.append(step_cost(lowered))
        one, whole = costs
        return max(0.0, whole - one) / ((self._block - 1) * one)

    def _pieces(self, row: Row, *, start: int = 0, reused: bool = False, fitted: bool = False,
                alone: bool = False) -> dict[Piece, bool]:
        """The pieces `row`'s prompt prefills in from its token `start` on, each ending where a step's does
        (`piece_end`), and where its request may read an earlier one's pages (`reused`), from each page's end;
        and whether one of that size ends no prompt, which a step may then run alone (`Dense.alone`). Each is
        cut, where `fitted`, to what the devices have room for now of the step that runs it, `alone` where it
        may."""
        length, rows, spans = len(row.prompt), self.rows, group_spans(row.groups)
        stateful = isinstance(rows, PagedRows) and rows.stateful
        kept = rows.boundaries(row, rows.pages[0].size) if isinstance(rows, PagedRows) and stateful else ()
        begins = {start}
        if isinstance(rows, PagedRows) and reused:
            begins |= set(range(rows.pages[0].size, length, rows.pages[0].size))
        fields = tuple(sorted(row.groups))

        def sized(begin: int, ends: Callable[..., int]) -> tuple[int, Piece]:
            end, pad = ends(), rows.chunk or 0
            while True:
                piece = self._piece([(begin, end, pad)])
                size = AdmittedSize(1, piece, fields, row.passes is not None, alone and end < length)
                fits, known = self._fitting([size]) if fitted else (size, {})
                if fits is not None:
                    return end, piece
                if (cut := shorter(size, ends(cut=1) - begin, known)) is None:
                    return end, piece
                pad = cut_piece(ends, begin, end, cut)
                end = ends(cut=pad)

        pieces: dict[Piece, bool] = {}
        met: set[tuple[int, bool]] = set()
        for begin in begins:
            # Past pages it shares, unless its slot holds its drafter's states after them (`Row.ran`).
            shares = begin > row.ran and not stateful
            while begin < length and (begin, shares) not in met:
                met.add((begin, shares))
                end, piece = sized(begin, functools.partial(
                    piece_end, length, begin, chunk=rows.chunk, spans=spans, kept=kept,
                    least=rows.least(shares) if self._splits else length))
                pieces[piece] = pieces.get(piece, False) or end < length
                begin, shares = end, False
        return pieces

    def _piece(self, spans: Sequence[tuple[int, int, int]]) -> Piece:
        """What sizes the step that prefills each of `spans`, a prompt's tokens `(start, end)` a row and the
        most a piece of it holds (0 for no bound), which it is padded to where that is short of its bucket."""
        width = max((min(shape_bucket(end - start, LEAST_PIECE), self.capacity,
                         most if end - start <= most else self.capacity) for start, end, most in spans),
                    default=0)
        goes_on = any(start for start, _, _ in spans)
        if self._apart is None:
            return Piece(width, continues=goes_on and not self._continuing)
        return Piece(width, self._slots(max(end for _, end, _ in spans)) if goes_on else width, goes_on)

    def _slots(self, end: int) -> int:
        """The slots of each row a prefill on a mesh of its own runs over whose pieces end by `end`; 0 where
        the prompts prefill beside the rows."""
        return 0 if self._apart is None else min(shape_bucket(end, LEAST_PIECE), self.capacity)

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
        sampler draws.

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
        a prefix (the rows prefill on the server's own mesh, and the model
        computes a prompt split as it computes it whole,
        `Serving.split_prefill_refusal`), a request drawing what it draws
        without it; rows drafting with prediction depths share a page where
        the tokens their depths read past it agree too. Where the model keeps
        a row's own state beside its pages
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
        draws on one mesh. A prompt that goes on from its own pieces, or
        after an earlier one's pages, is lent what its row holds
        (`dew.inference.serving_apart`).

        Weights on a mesh are served on that mesh. The slots, the admission
        and the pages are split over its row axes, so the number of row
        groups must divide the slots and the admission. The admission
        caps the prompts a step prefills, by default every slot: a step takes
        as many of those waiting as its devices have room for its workspace
        beside the weights and the cache (`_sized`), and prefills a prompt one
        row of which passes it in pieces. The model decodes its stack and sequences whole on a
        mesh with a stage or sequence axis (`dew.nn.sharding.whole`). On a
        mesh over several processes each process seats and reads its own
        groups' rows and the pool steps the server together (`run`).

        `decode_steps` runs that many iterations per device call, so the host
        launches the step's kernels once per call; on a tensor axis those
        launches take about as long as the step. Requests are seated, and
        draws read, only at call boundaries, so a request waits up to
        `decode_steps` iterations for its slot. The draws are the same for any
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
        model, rows, rounded = served_rows(task, cache, strategy, chunk, slots, capacity, groups,
                                           decode_steps, apart=prefill_mesh is not None)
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
                admission=slots if admission is None else admission,
                default_budget=task.max_new_tokens,
                max_length=task.max_length,
                decode_steps=decode_steps, prefix=task.prefix, precision=task.precision,
                progress=task.progress, prefill_mesh=prefill_mesh, n=task.n,
            )

    @property
    def _block(self) -> int:
        """The tokens a decoding step feeds a row at most: one, or a speculative block's."""
        plan = self.rows.placement.plan
        return 1 if plan is None else plan.block

    @functools.cached_property
    def _held_tables(self) -> HeldRows:
        """The host tables the weights hold, padded past their own rows or not, which a reload hands at any
        placement's rows (`engine.checked`) and a prefill mesh copies at their own (row 19475): as the
        weights are placed, which a reload or a release keeps."""
        return held_tables(self.model, self.variables)

    @functools.cached_property
    def _opening(self) -> np.ndarray | None:
        """What a fresh row's first block drafts by (`DecoderState.acceptance`); None where the server's plan
        prices no draft."""
        return opening_acceptance(self.rows.placement.plan)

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

        Every running row keeps the tokens it drew and prefills its prompt and those again under the new
        weights before it draws on, so each token is drawn from one snapshot's own reading of all before it:
        no key, recurrent state, drafter state or score of the old weights is read again, and a reload costs
        a prefill of each running row. Old prefixes stop being shared. A released server opens a fresh
        cache."""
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
                incoming = checked(variables, self._source_shapes, self._held_tables)
            else:
                incoming = normalized(stored_layers(self.model, variables), self._layered_shapes,
                                      tables=self._held_tables)
                if staged:
                    incoming = normalized(restaged(sites, incoming, served), self._source_shapes,
                                          tables=self._held_tables)
        # Packed where its members are, a group holding a host member on the host
        # (`projections._concatenated`), each leaf placed once, on the served placement (`reloaded`,
        # row 10822), straight into the layout the step reads it in (`parameter_formats`); a prefill mesh's
        # copy placed from it on its own. Both lie before either is served, on every process, so a reload that
        # fails leaves the server on the weights, the rows and the cache it had (row 19428).
        packed = pack_projections(incoming, self._weight_groups)

        def placed() -> tuple[Variables, Variables | None]:
            # A host table handed at another placement's padding holds zeros past its rows (row 19475), each
            # process reading its own shards: refused on every process where one finds otherwise.
            zero_padded(incoming, self._source_shapes, self._held_tables)
            held = reloaded(packed, self.variables, borrowed=borrowed, formats=self._weight_formats)
            return held, None if self._apart is None else self._apart.copied(held)

        (served, copied), _ = self._agreed("reloaded weights", placed, lambda _: None)
        with self._context():
            opening = self._store_opening(served, self.progress if progress is None else progress)
        self._seated_again()
        self.variables = served
        if self._apart is not None and copied is not None:
            self._apart.variables = copied
        self._bindings.clear()
        if progress is not None:
            self.progress = progress
        self.rows.reloaded()
        if self.released:
            with self._context():
                self._open(opening)
        else:
            self._use_store(opening)

    def _seated_again(self) -> None:
        """Return every running row to the queue's head, in its seating order, to prefill its prompt and its
        draws under the weights served now (`reload`): the draws of the call in flight read first, which the
        old weights made whole; the states their finished rows left for later prompts kept no more; and the
        slots stopped by the next step, on every process alike (`_seated`)."""
        self._settle()
        self._finished = []
        self._holding.clear()
        for slot, row in sorted(self._rows.items(), key=lambda pair: pair[1].seat, reverse=True):
            self._preempted(slot, row, self._unseated)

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
        return self._enqueued(prompt, max_new_tokens, row_seed(key, self.prng), 0, adapter, loop_passes)

    def cancel(self, ticket: Ticket) -> None:
        """Withdraw `ticket`'s request, from any thread: one still waiting is dropped where it would seat
        (the ticket's own `cancel`), and one running is retired at the next step, each of its rows' slots
        drawing nothing more from that step and its pages back before any request seated after reads them
        (`_retired`), its ticket settled with `CancelledError` (row 17628: a rollout its scheduler cancelled
        kept its slot and its pages to its budget's end). A finished request is left as it is."""
        if ticket.done() or ticket.cancel():
            return
        with self._withdrawal:
            self._withdrawing.setdefault(ticket, CancelledError("the request was withdrawn while it ran"))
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
        passes = own_passes(passes, self.model, self.rows.placement.plan)
        positions = None
        context = None
        if isinstance(prompt, (str, ModelInputs)):
            inputs = prepared_inputs(self.processor, prompt, images=None)
            conditioning = dict(inputs.conditioning)
            if self.cross is not None and CONTEXT in conditioning:
                context = request_context(conditioning.pop(CONTEXT),
                                          conditioning.pop(CONTEXT_LENGTHS, None), *self.cross)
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
                # continuation's past its first folded again (`row_keys`). An array's bits are read as the
                # row is seated, where they are there by then (`Row.named`).
                hasher.update(b"seed" + np.asarray(seed).tobytes() if isinstance(seed, int) else b"key")
                hasher.update(np.int64(fold).tobytes())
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
                   unkeyed=self.keyed and not isinstance(seed, int), adapter=chosen, passes=passes)

    def _book_capture(self, slot: int, row: Row) -> None:
        """Keep the state the call leaves in `slot` where the row's piece ends at a boundary it keeps
        (`Row.snapshots`, `PagedRows.kept`). An entry two rows book in one call keeps the later
        booking's state, as `States` names it."""
        if row.prefilled not in row.snapshots or not isinstance(self.rows, PagedRows):
            return
        if (entry := self.rows.kept(row)) is not None:
            # A later booking of one entry replaces an earlier.
            self._captures = [*without(self._captures, entry), (slot, entry)]

    def _ends(self, row: Row) -> Callable[..., int]:
        """Where the seated `row`'s next piece ends (`piece_end`), by the `cut` it is called for."""
        length, start = len(row.prompt), row.prefilled
        return functools.partial(piece_end, length, start, chunk=self.rows.chunk,
                                 spans=group_spans(row.groups), kept=row.snapshots,
                                 least=self.rows.least(row.ran < start) if self._splits else length)

    def _next_piece(self, row: Row) -> NextPiece:
        """The seated `row`'s next prompt piece, ending where `piece_end` says: at most the server's `chunk`
        and what its devices have room for as this step is sized (`Row.cut`), with the end of the shortest it
        could be."""
        ends = self._ends(row)
        end = ends(cut=row.cut)
        return NextPiece(row.prefilled, end, ends(cut=1), row.cut or self.rows.chunk or 0,
                         end == len(row.prompt), tuple(sorted(row.groups)), row.seat)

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
                self._grow_pool(part, self._sizes_said(said))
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
                if (sized := self._sized(said)) is not None:
                    size, admitting = sized
                    break
                # A row's piece was cut to what its devices have room for, or fits none: seat again.
                continue
            holding = any(held["holding"] for held in said)
            if not (holding or any(held["retiring"] for held in said)):
                # Work is left that no seating took (a request queued after the seating read the queue, or one
                # whose prefix the store is reading) and no slot a step frees: the next step seats it, no call
                # driving no row (row 17725's review).
                self._settle()
                next_read(row.fetch for row in list(self._waiting.queue))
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
            admission = self._admit([waiting if group in admitting else []
                                     for group, waiting in enumerate(pending)], size)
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
        with self._context():
            # A finished row's state first, before a spill reads its entry or a restore seats it.
            self._kept_states(finished)
            # Reclaimed pages are read before anything writes them.
            self._copied("page", booked)
            # A state giving way goes to the host, and one a seated row reads comes back, before restores.
            self._copied("state", booked)
            if restores:
                self._resident, self._carried = self._movers["restored"](
                    self._resident, self._carried, self._states, *padded(restores, self.slots, 0))
                self._restores = []
            if any(held["tables"] for held in booked):
                self._resident, self._carried = self._movers["written_tables"](
                    self._resident, self._carried, *self._placed(tables))
            placement, admission, admitted_size = call = self._next_call(said, size, admission)
            if (placement, admitted_size) not in self._calls:
                self._calls[placement, admitted_size] = call._replace(admission=shapes_of(admission))
            program = self._over.taken(placement, admission)
            for row in self._rows.values():
                row.held = row.due
            error, (self._resident, self._carried, draws) = program(
                self.model, self.variables, self.pad_id, placement, self.decode_steps,
                self._resident, self._carried, admission, self.transforms, self.stopping, self.grammar,
                self.progress, self.sampling.head)
            if captures:
                self._states = self._movers["captured"](self._states, self._resident, self._carried,
                                                        *padded(captures, self.admission, 1))
                self._captures = []
        self._extent = max(held["reach"] for held in said)
        if ahead := max(held["ahead"] for held in said):
            self._compile_ahead(ahead, self._sizes_said(said))
        self._call_ahead(said, admitted_size)
        self.steps += 0 if placement.alone else self.decode_steps
        self._settle()
        # The call just made draws nothing at a withdrawn row's slot (`_stopped`), and the one before it has
        # been read: the slot is free for the next seating.
        self._retiring.clear()
        self._pending = (error, draws)

    def _next_call(self, said: Sequence[Mapping], sized: AdmittedSize, admission: Admission | None) -> Call:
        """This step's call: its placement, and the admission of `sized` it takes, its prompts prefilled where
        a mesh of their own does (`_prefilled_apart`), None for a decoding step. Each row runs at its own
        count of a looped model's passes while a seated row on any process gives one, the one program of every
        count, compiled at the first (`Dense.counted`); each step reads and feeds the rows as many slots and
        tokens as they take (`_needed`), where it is compiled."""
        if admission is None:
            held = self._read_to(said, counted=sized.counted)
            return Call(self._decoding(held, counted=sized.counted), None)
        if self._apart is not None:
            admission = self._prefilled_apart(admission, sized)
        held = self._admits_to(said, sized)
        self._over.admits.setdefault(sized, set()).add(held)
        return Call(self._admitting(sized, held), admission, sized)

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
                *padded(finished[start:start + self.admission], self.admission, 1))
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
        return admitted_types(self.model, self.variables, self.pad_id,
                              self._blank(self.admission // self.groups, 1, ()), self.rows.placement,
                              self.progress)

    def _prefilled_apart(self, admission: Admission, size: AdmittedSize) -> Admission:
        """`admission` with its pieces' rows as their prefill on a mesh of its own leaves them, moved onto the
        decoding rows', those that go on lent what their slots hold (`PoolPrograms.lent`)."""
        apart, lending = self._apart, self._over.lent
        assert apart is not None and lending is not None
        lent = None if not size.piece.continues else lending(
            *self._lending(size, admission), self._resident, self._carried, admission.slots, admission.tables)
        return dataclasses.replace(admission, prefilled=apart.prefilled(
            self.model, self.pad_id, self._admitting(size), size.piece, admission,
            self.progress, lent, onto=self._landing))

    def _shaped_apart(self, admission: Admission, size: AdmittedSize
                      ) -> tuple[Admission, jax.stages.Compiled, int]:
        """The shapes of `admission`, itself shapes, with its pieces' rows as `_prefilled_apart` brings them;
        the prefill's executable, compiled and not run; and the bytes each device there is sent for it."""
        apart, over = self._apart, self._over
        assert apart is not None and over.lent is not None
        lent = None if not size.piece.continues else jax.eval_shape(
            functools.partial(over.lent.function, *self._lending(size, admission)), *over.state,
            admission.slots, admission.tables)
        executable, left, sent = apart.prepared(
            self.model, self.pad_id, self._admitting(size), size.piece, admission,
            self.progress, lent, onto=self._landing)
        return dataclasses.replace(admission, prefilled=left), executable, sent

    def _lending(self, size: AdmittedSize, admission: Admission) -> tuple[int, int | None, tuple | None]:
        """What `lent_rows` reads of the rows of an admission of `size` that go on, its static arguments."""
        assert self._apart is not None
        return self._apart.lending(self.model, self._over.weights, self.rows, size.piece.slots,
                                   admission.slots.shape[0])

    @property
    def _landing(self) -> jax.sharding.Sharding:
        """Where an admission's rows lie on the decoding mesh, or the default device where there is none."""
        return self._keyed_on if self._admitted is None else self._admitted

    def _owed(self) -> dict[Kind, list[list[list[int]]]]:
        """The copies this process's seating owes of its pool's pages and of its row states' entries, as every
        process's calls take them (`serving_moves.Places.owed`)."""
        if not isinstance(self.rows, PagedRows):
            return {}
        parts = {group: self.rows.pages[group] for group in self._local}
        pages = self._places["page"].owed({group: part.drained() for group, part in parts.items()})
        states = self._places["state"].owed({group: part.states.drained() for group, part in parts.items()
                                             if part.states is not None})
        return {"page": pages, "state": states}

    def _copied(self, kind: Kind, booked: Sequence[Mapping[str, list[list[list[int]]]]]) -> None:
        """Make the copies every process `booked` (`_owed`): the pool's pages' before the step's program
        writes any page, its row states' entries' before the step's restores."""
        out, back = ([(group, place) for held in booked if kind in held for group, place in held[kind][side]]
                     for side in (0, 1))
        if not out and not back:
            return
        rows = self.rows
        assert isinstance(rows, PagedRows)
        reading, writing = (("read_pages", "written_pages") if kind == "page"
                            else ("read_entries", "written_entries"))

        def read(places: np.ndarray) -> Variables:
            held = (self._resident, self._carried) if kind == "page" else (self._states,)
            return self._movers[reading](*held, places)

        def write(places: np.ndarray, held: Variables) -> None:
            if kind == "page":
                self._resident, self._carried = self._movers[writing](
                    self._resident, self._carried, places, held)
            else:
                self._states = self._movers[writing](self._states, places, held)

        def home(leaves: Variables) -> Sequence[np.ndarray]:
            # A pool's places come home with every process agreeing; a server of one process's alone.
            return (jax.tree.leaves(collective_host(leaves, phase=f"the prefix cache's {kind}s"))
                    if self.pooled else pinned_get(jax.tree.leaves(leaves)))

        if kind == "page":
            shapes = page_shapes(self._resident, self._carried, rows.width)
        else:
            assert self._state_shapes is not None, "a state moves where rows keep one"
            shapes = entry_shapes(self._state_shapes, rows.width)
        self._places[kind].move(out, back, rows.pages[0].pool if kind == "page" else rows.states, read=read,
                                home=home, write=write, shapes=shapes, placed=self._placed)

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
        base = row_seed(key, self.prng)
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
        on before the step (`_agreed`): whether this process has work, each of its groups' pieces
        (`_next_piece`) and the states it restores; the slots of the rows it retired (`_retired`), which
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
        retired, self._unseated = [*self._unseated, *self._retired()], []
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
        self.rows.fetch_ahead(self._waiting.queue, self.slots)
        seated = [] if part else self.rows.seat(self._waiting.queue, free, room, self._claimed)
        if (not part and isinstance(self.rows, PagedRows) and self.rows.short
                and self.rows.pages[0].count < self.rows.most
                and (self._grows or not (self._rows or seated or self._retiring or self._holding))):
            part = self._wanted(self.rows.short)
        # After seating: a request another thread submitted while the queue
        # was read is seated too, and is admitted after it was submitted.
        now = time.perf_counter()
        for slot, row in seated:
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
        # Each group's rows that go on this step, oldest first, by their next pieces.
        pieces = [[group, [self._next_piece(row) for _, row in waiting]]
                  for group, waiting in enumerate(pending) if waiting]
        # Whether a seated row runs a count of a looped model's passes of its own (`Row.passes`).
        counted = any(row.passes is not None for row in self._rows.values())
        # Whether work is left once the seating dropped each request cancelled as it waited (row 17725: read
        # before it, a cancelled request's place in the queue launched a call that drove no row).
        busy = self._busy()
        drawing = [row for row in self._rows.values() if row.prefilled == len(row.prompt)]
        reach = [row.due for row in drawing] + [self._due(row, self._next_piece(row).end)
                                                for row in self._rows.values() if row not in drawing]
        return pending, {"busy": busy, "pieces": pieces,
                         "restores": [list(pair) for pair in self._restores], "counted": counted,
                         "retired": retired, "running": bool(self._rows), "retiring": bool(self._retiring),
                         "holding": bool(self._holding), "part": part, "ready": self._larger_ready(),
                         "ahead": (ahead := self._foreseen()), "deepest": self._deepest(),
                         "sizes": self._waiting_sizes() if ahead or part else [],
                         "draws": bool(drawing),
                         "decodes": [list(held) for held in sorted(self._over.decodes)],
                         "admits": ({repr(size): [list(held) for held in sorted(compiled)]
                                     for size, compiled in self._over.admits.items()}
                                    if self.pooled or any(pending) else {}),
                         "calls_behind": self._behind is not None and not self._behind[1].done(),
                         "reach": max(reach, default=0)}

    def _due(self, row: Row, end: int) -> int:
        """The slots `row` holds once a call prefills its prompt to `end`: the piece's, and where it ends the
        prompt what the call writes past it (`call_writes`)."""
        placement = self.rows.placement
        fed = call_writes(self.decode_steps, placement.plan, admitting=True, mixed=placement.mixed)
        return end if end < len(row.prompt) else min(row.most, end + fed)

    def _sized(self, said: Sequence[Mapping]) -> tuple[AdmittedSize, tuple[int, ...]] | None:
        """The size of this step's admission of the pieces every process said wait (`_seated`), and the groups
        whose rows it takes: as many of each group's as the devices have room for the step's workspace beside
        what lies there (`_fitting`), the oldest first, the rest a later step's; where one a group is already
        too many, the group's alone whose row was seated first. Where that one row's own piece passes the
        room, its piece is cut to what fits, for this step alone (`Row.cut`), or where there is none shorter
        its request fails (`_cut`), and None: the rows are to be seated again. The next step reads its own
        room from the server's `chunk` on. No step known to pass its devices' room is launched, and no row
        pays for another's piece."""
        waiting = {group: [NextPiece(*piece) for piece in pieces] for held in said
                   for group, pieces in held["pieces"]}
        counted, draws = (any(held[name] for held in said) for name in ("counted", "draws"))

        def sized(rows: int, groups: tuple[int, ...]) -> AdmittedSize:
            pieces = [piece for group in groups for piece in waiting[group][:rows]]
            return AdmittedSize(
                rows, self._piece([(piece.start, piece.end, piece.most) for piece in pieces]),
                tuple(sorted({name for piece in pieces for name in piece.fields})), counted,
                # Pieces that end no prompt, where no row draws, run no iteration after them.
                self._iterates and not draws and not any(piece.final for piece in pieces))

        groups: tuple[int, ...] = tuple(sorted(waiting))
        if not groups:
            return sized(0, groups), groups
        candidates = [sized(rows, groups) for rows in admission_counts(
            max(map(len, waiting.values())), self.admission // self.groups)]
        size, known = self._fitting(candidates)
        first = min(groups, key=lambda group: (waiting[group][0].seat, group))
        if size is None and len(groups) > 1:
            groups, candidates = (first,), [sized(1, (first,))]
            size, known = self._fitting(candidates)
        if size is None:
            piece = waiting[first][0]
            self._cut(first, piece, shorter(candidates[-1], piece.least - piece.start, known))
            return None
        return size, groups

    def _fitting(self, candidates: Sequence[AdmittedSize]
                 ) -> tuple[AdmittedSize | None, Mapping[AdmittedSize, Sequence[Fit]]]:
        """The most rows of `candidates`, one step's admission at each count it could take, the most first,
        that the devices have room for now, compiling those worth it (`next_size`), None where they have
        none for one row; and what is known of the sizes like them (`_fits`), nothing where some process's
        devices state no memory, which takes every row."""
        alike, whole = {size[2:] for size in candidates}, (self.capacity, self._block)
        while True:
            over = self._over
            known = self._fits({size for size in (*over.placed, *(
                size for size, held in over.admits.items() if whole in held)) if size[2:] in alike})
            if known is None:
                return candidates[0], {}
            size = next_size(candidates, known)
            if size is None or size in known:
                return size, known
            self._terms(size)

    def _fits(self, sizes: Collection[AdmittedSize]) -> dict[AdmittedSize, list[Fit]] | None:
        """What room the devices have now for each admission of `sizes` that every process has compiled, on
        each mesh it runs on (`_terms`), agreed in one round: the allocators state it at each admission, as
        whatever else the devices hold comes and goes (a trainer's arrays beside a server released and loaded
        again: row 19435). None where some process's devices state no memory."""
        lie = (*(() if self._apart is None else (self._apart.whole,)), self._carried.active.sharding)
        meshes = [sorted(lies.addressable_devices, key=lambda device: device.id) for lies in lie]
        # No bound, in a number every process says: more times over than tokens fill the server's cache.
        ample = float(self.slots * self.capacity)

        def read() -> tuple[bool, dict[str, list[Fit]]]:
            # Asked before any program is: where no memory is stated, none is read or compiled to be judged.
            bounded = [stated([device_memory(device) for device in devices]) for devices in meshes]
            if not any(bounded):
                return False, {}
            return True, fits_now(meshes, bounded, {repr(size): self._terms(size) for size in sizes}, ample)

        every = self._agreed("the admissions' room", read, lambda held: [
            held[0], {name: [list(fit) for fit in fits] for name, fits in held[1].items()}])[1]
        if not all(bounded for bounded, _ in every):
            return None
        return agreed_fits(sizes, [fits for _, fits in every])

    def _cut(self, group: int, piece: NextPiece, most: int | None) -> None:
        """Cut the next piece of `group`'s oldest waiting row, `piece`, to `most` tokens for this step
        (`Row.cut`, `cut_piece`), where its slot is this process's. It writes the rest of its pages in later
        steps then, so a row that named one of those returns to the queue. None, no shorter piece computes its
        tokens and no device has room for this one: its request fails, which the next seating retires
        (`_retired`), and the rest run."""
        if group not in self._local:
            return
        size = self.slots // self.groups
        row = next(row for slot, row in self._rows.items()
                   if slot // size == group and row.prefilled < len(row.prompt))
        if most is None:
            with self._withdrawal:
                self._withdrawing.setdefault(row.ticket, MemoryError(
                    f"prefilling {piece.end - piece.start} of the request's tokens in one piece takes more "
                    "workspace than the server's devices have room for beside its weights and cache, and no "
                    "shorter piece computes them"))
            return
        row.cut = cut_piece(self._ends(row), piece.start, piece.end, most)
        self.rows.deferred(row)
        self._misled(self.rows.unwritten(row), row.seat, self._unseated)

    def _misled(self, lost: set[tuple[int, int]], seat: int, retired: list[int]) -> None:
        """Return to the queue (`_preempted`) each row seated after `seat` that names a page of `lost`, which
        no row writes before it is read now, and each that names one of its own."""
        # In the order they were seated, as each names pages of rows seated before it.
        misled = []
        for slot, row in sorted(self._rows.items(), key=lambda pair: pair[1].seat):
            if row.seat > seat and any((row.group, page) in lost for page in row.pages):
                misled.append((slot, row))
                lost |= self.rows.unwritten(row)
        for slot, row in reversed(misled):
            self._preempted(slot, row, retired)

    @property
    def _iterates(self) -> bool:
        """Whether an admitting step runs more than its prompts' forward: a block's draft and verify, or
        iterations after its first."""
        return self._block > 1 or self.decode_steps > 1

    @functools.cached_property
    def _splits(self) -> bool:
        """Whether a prompt prefills in pieces here: its model computes it so, and the rows a piece goes on
        from are read by the step or on the mesh that prefills it."""
        read = isinstance(self.rows, PagedRows) or self._apart is not None or self.mixed_refusal is None
        return read and unserved_modes(self.model, chunked=True) is None

    @property
    def _continuing(self) -> bool:
        """Whether every admitting step's pieces may go on from others: a prompt in the pieces of `chunk`, or
        after a prefix's pages."""
        return self.rows.placement.continuing or self.rows.chunk is not None

    def _admitting(self, size: AdmittedSize, held: tuple[int, int] | None = None) -> Placement:
        """The placement of the step that admits prompts of `size`, reading and feeding each row `held` slots
        and tokens (`_admits_to`; None for every slot and the plan's whole block), its pieces going on from
        others where they all may (`_continuing`) or some of them do (`Piece.continues`); one that runs them
        alone (`Dense.alone`) feeds no block, so it is one program at any."""
        slots, tokens = held or (self.capacity, self._block)
        return dataclasses.replace(
            self._decoding((slots, self._block if size.alone else tokens), counted=size.counted),
            alone=size.alone, continuing=self._continuing or (self._apart is None and size.piece.continues))

    def _terms(self, size: AdmittedSize) -> tuple[Terms, ...]:
        """What the programs that admit `size` place on each mesh they run on, as their compiles state it, the
        ones a step runs, compiled where they are not yet: the prefill's on a mesh of its own, where there is
        one, then the step's on the server's devices, each with what the mesh is sent for it, which lands
        after the room is read (the admission; the rows a prefill mesh is lent, and those it hands back).
        Read once a size of the pool."""
        over = self._over
        if size not in over.placed:
            terms: list[Terms] = []
            with self._context():
                admission = self._blank(size.rows, size.piece.width, size.fields)
                if self._apart is not None:
                    admission, executable, sent = self._shaped_apart(admission, size)
                    terms.append(placed_after(executable, sent))
                executable = self._compiled(over, Call(self._admitting(size), admission, size))
                terms.append(placed_after(executable, placed_bytes(
                    admission, jax.tree.map(lambda _: self._landing, admission))))
            over.placed[size] = tuple(terms)
        return over.placed[size]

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
                self.preempted += 1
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

    def _grow_pool(self, part: int, sizes: Sequence[AdmittedSize]) -> None:
        """Grow each group's part of the pool to `part` pages or the least size past it compiled already,
        every process together (`step`): the ledgers' new pages free (`Pages.extend`), the server's programs
        those over the larger pool (`_taken_over`), and the state moved onto it, every page where its table
        names it (`grown_program`); the old pool's programs go with it."""
        assert isinstance(self.rows, PagedRows)
        held, ahead = self.rows.pages[0].count, () if self._ahead is None else (self._ahead[0],)
        part = min((size for size in (*self._ready, *ahead) if size >= part), default=part)
        with self._context():
            # One process that cannot compile them stops each here, none moving its state alone.
            over, _ = self._agreed("a larger pool's programs", lambda: self._taken_over(part, sizes),
                                   lambda _: None)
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

    def _taken_over(self, part: int, sizes: Sequence[AdmittedSize]) -> PoolPrograms:
        """The programs over a pool of `part` pages a group: those compiled before it grew (`prepare`,
        `_compile_ahead`, waited for where they still compile), else compiled here, for the same calls."""
        if part in self._ready:
            return self._ready[part]
        if self._ahead is not None:
            (size, thread, compiled), self._ahead = self._ahead, None
            thread.join()
            if size == part:
                return compiled.result()
        assert isinstance(self.rows, PagedRows)
        judged = dict.fromkeys((*sizes, *self._over.placed), ())
        calls = [*self._foreseen_calls(), *self._admitting_calls(judged)]
        return self._compiled_over(part, calls, {self.rows.pages[0].count: self._over})

    def _compile_ahead(self, part: int, sizes: Sequence[AdmittedSize] = ()) -> None:
        """Compile what the server runs over a pool of `part` pages a group behind its steps, on a thread of
        its own (`compiled_behind`), for the calls it has made (`_foreseen_calls`) and the admitting steps
        its waiting requests come to (`sizes`, which that thread shapes too), so the pool grows to it with no
        step waiting. Every process starts it at one step, and its agreements are a stream of their own."""
        assert isinstance(self.rows, PagedRows)
        calls, smaller = self._foreseen_calls(), {self.rows.pages[0].count: self._over}
        judged = dict.fromkeys((*sizes, *self._over.placed), ())

        def compiling() -> PoolPrograms:
            waiting = self._admitting_calls(judged)
            return self._compiled_over(part, [*calls, *waiting], smaller)

        thread, compiled = compiled_behind(self._context, compiling, name="serving-pool-ahead",
                                           stream=self._stream)
        compiled.add_done_callback(lambda ended: ended.exception() is None or _log.warning(
            "a server's pool of %d pages a group did not compile behind its steps; its rows draw on in the "
            "pool it has", part, exc_info=ended.exception()))
        self._ahead = part, thread, compiled

    def _read_to(self, said: Sequence[Mapping], *, counted: bool) -> tuple[int, int]:
        """The slots and the tokens of a block the next decoding step reads and feeds each row (`_least`). A
        step that runs rows at their own counts of a loop's passes compiles each as it meets it."""
        needed = self._needed(said)
        return needed if counted else self._least(needed, (held["decodes"] for held in said))

    def _least(self, needed: tuple[int, int], compiled: Iterable[Iterable[Sequence[int]]]) -> tuple[int, int]:
        """What a step reads and feeds each row: as many slots and tokens as its rows take, `needed`, where
        every process has `compiled` that step, else the least one compiled that holds them, the step of every
        slot and the plan's whole block last, whose compile chose the layout or stated the step's workspace
        (`_terms`) before any ran: a row that reaches further or drafts deeper waits on no compile."""
        slots, tokens = needed
        ready = held_by_all(compiled) | {(self.capacity, self._block)}
        return min((held for held in ready if held[0] >= slots and held[1] >= tokens),
                   key=lambda held: (held[0] * held[1], held))

    def _needed(self, said: Sequence[Mapping], admitted: AdmittedSize | None = None) -> tuple[int, int]:
        """The slots the rows of every process, as each `said`, hold once the next call runs, and the tokens
        its deepest feeds, each as its own bucket (`_reached`, `_width`); of a step that runs the `admitted`
        pieces alone, which feeds none, the plan's whole block."""
        reach = self._reached(max(held["reach"] for held in said))
        return (self.capacity if reach is None else reach,
                self._block if admitted is not None and admitted.alone else
                self._width(max(held["deepest"] for held in said)))

    def _width(self, deepest: int) -> int:
        """The tokens a speculative step feeds a row whose deepest drafts by `deepest`: the least power of two
        that holds them, the plan's block at most, so a server compiles a handful."""
        return min(self._block, 1 << (deepest - 1).bit_length())

    def _deepest(self) -> int:
        """The tokens the deepest of this process's rows may feed in the next call's blocks: a row deepens by
        one a block at most (`dew.sampling.strategies.draft_depth`), past what it fed as the last read call
        left it, over the blocks of the call in flight and of the next."""
        if self._opening is None:
            return self._block
        unread = self.decode_steps * (1 + (self._pending is not None)) - 1
        depths = [self._opening if row.acceptance is None else row.acceptance for row in self._rows.values()]
        return min(self._block, max((int(depth[2]) for depth in depths), default=1) + unread)

    def _decoding_call(self, held: tuple[int, int]) -> Call:
        """The decoding step that reads and feeds each row `held` (`_read_to`), as a call."""
        return Call(self._decoding(held), None)

    def _decoding(self, held: tuple[int, int], *, counted: bool = False) -> Placement:
        """The placement of the decoding step that reads and feeds each row `held` (`_read_to`)."""
        slots, tokens = held
        return dataclasses.replace(self.rows.placement, counted=counted,
                                   reach=None if slots == self.capacity else slots,
                                   width=None if tokens == self._block else tokens)

    def _admits_to(self, said: Sequence[Mapping], size: AdmittedSize) -> tuple[int, int]:
        """The slots and the tokens of a block an admitting step of `size` reads and feeds each row
        (`_least`)."""
        return self._least(self._needed(said, size), (held["admits"].get(repr(size), ()) for held in said))

    def _call_ahead(self, said: Sequence[Mapping], admitted: AdmittedSize | None) -> None:
        """Compile behind the steps, on a thread of its own (`compiled_behind`), the decoding step the rows
        need where some process lacks it (`_needed`), or once a row holds past half of that one's slots, the
        one of the next reach; else the admitting step just run (`admitted`, None for none), where it read or
        fed the rows more than they take. Every process starts it at one step, its agreements a stream of
        their own; one that did not compile is not tried again, its rows read by the steps that hold more."""
        if any(held["calls_behind"] for held in said) or any(held["counted"] for held in said):
            return
        if self._behind is not None:
            (chosen, compiled), self._behind = self._behind, None
            if compiled.exception() is not None:
                self._forgone(*chosen)
        slots, tokens = needed = self._needed(said)
        further = self._reached(slots + 1) if 2 * max(held["reach"] for held in said) > slots else slots
        ready = held_by_all(held["decodes"] for held in said) | {(self.capacity, self._block)}
        wanted: list[tuple[AdmittedSize | None, tuple[int, int]]] = [
            (None, held) for held in (needed, (further or self.capacity, tokens)) if held not in ready]
        if admitted is not None and self._admits_to(said, admitted) != self._needed(said, admitted):
            wanted.append((admitted, self._needed(said, admitted)))
        chosen = next((step for step in wanted if step not in self._uncompiled), None)
        if chosen is None:
            return
        over, (size, held) = self._over, chosen

        def compiling() -> None:
            self._compiled_for(over, [self._decoding_call(held)] if size is None else
                               self._admitting_calls({size: (held,)})[1:])

        _, compiled = compiled_behind(self._context, compiling, name="serving-call-ahead",
                                      stream=None if self._stream is None else f"{self._stream}/call")
        compiled.add_done_callback(lambda ended: ended.exception() is None or _log.warning(
            "a server's step %s did not compile behind its steps, which read and feed more", chosen,
            exc_info=ended.exception()))
        self._behind = chosen, compiled

    def _waiting_sizes(self) -> list[tuple]:
        """The admitting steps this process's waiting requests, as many as its slots, and its rows still
        prefilling come to (`_admitted_sizes`), each by what is left of its prompt past the pages it shares
        now: what a pool compiled behind the steps is compiled for beside the calls made."""
        waiting = [row for row in self._rows.values() if row.prefilled < len(row.prompt)]
        waiting += list(self._waiting.queue)[:self.slots]
        parts = self.rows.pages if isinstance(self.rows, PagedRows) else ()

        def held(row: Row) -> int:
            shared = (len(part.shared(row.prompt, row.salt)) * part.size for part in parts)
            return max(row.prefilled, *shared, 0)

        return [tuple(size) for size in self._admitted_sizes(
            [(row, self._pieces(row, start=held(row))) for row in waiting], len(waiting))]

    @staticmethod
    def _sizes_said(said: Sequence[Mapping]) -> list[AdmittedSize]:
        """The admitting steps any process's waiting requests come to (`_waiting_sizes`), alike on each."""
        return sorted({AdmittedSize(rows, Piece(*piece), tuple(fields), counted, alone) for held in said
                       for rows, piece, fields, counted, alone in held["sizes"]})

    def _foreseen_calls(self) -> list[Call]:
        """The calls the server has made, and the decoding steps its rows come to over a larger pool: at the
        reach their slots take now (`_extent`), at the one past it, and at every slot."""
        slots = self._reached(self._extent) or self.capacity
        further = self.capacity if slots == self.capacity else self._reached(slots + 1) or self.capacity
        return [*self._calls.values(), *(self._decoding_call((reach, self._block))
                                         for reach in dict.fromkeys((self.capacity, slots, further)))]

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
        """Preempt `row` from `slot`, so a row seated before it in a pool at its most takes its pages, or it
        reads the weights a reload installed (`_seated_again`): its pages go back (`PagedRows.release`), its
        slot held until the call in flight there is read (`_retiring`) and stopped before the next
        (`_stopped`), as a withdrawn row's; the row heads the queue again, its prompt its request's and
        every draw read so far, which it prefills again (from a prefix cache's pages where they are kept)
        and draws on from, at its step, with its key, history and grammar where they were
        (`Admission.steps`). The draws the call in flight makes there no row reads; the row draws them
        again."""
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
        row.restore, row.ran, row.snapshots, row.cut = None, 0, (), None
        self._retiring.add(slot)
        retired.append(slot)
        self._waiting.returned(row)

    def _retired(self) -> list[int]:
        """Retire each request withdrawn while it ran (`_withdrawing`), every continuation at once: each of
        its seated rows leaves its slot, held unseated until the draws a call in flight made there are read
        (`_retiring`), its pages back (`release`); each still waiting leaves the queue, holding none yet; its
        ticket settled with what ended it. A row that names a page a withdrawn one was still to write
        returns to the queue (`_preempted`), as does each that names one of its own. The slots its rows left,
        which no call after drives (`step`)."""
        with self._withdrawal:
            withdrawn, self._withdrawing = self._withdrawing, {}
        if not withdrawn:
            return []
        left = [slot for slot, row in self._rows.items() if row.ticket in withdrawn]
        lost: set[tuple[int, int]] = set()
        for slot in left:
            row = self._rows.pop(slot)
            lost |= self.rows.unwritten(row)
            self.rows.release(row)
            self._retiring.add(slot)
        self._misled(lost, 0, left)
        self._waiting.withdrawn(lambda row: row.ticket in withdrawn)
        for ticket, ended in withdrawn.items():
            self._gathering.pop(ticket, None)
            # One whose rows all finished before the step read its withdrawal keeps its generation.
            if not ticket.done():
                settled(ticket, ended)
        return left

    def _carries(self, width: int, grouped: Sequence[str]) -> dict[str, RowField]:
        """What each row of an admission of pieces padded to `width` tokens that carry the `grouped` fields
        holds, by name (`row_fields`)."""
        loop = self.model.loop if isinstance(self.model, Looped) else None
        return row_fields(width, grouped, key=key_data(self.prng), slots=self.slots // self.groups,
                          pages=self.rows.width, capacity=self.capacity, opening=self._opening,
                          passes=0 if loop is None else loop.steps,
                          context=None if self.cross is None else (
                              self.cross[0].context_length, *self.cross[1:]))

    def _blank(self, rows: int, width: int, grouped: Sequence[str]) -> Admission:
        """The shapes of an admission of `rows` rows a group whose pieces, padded to `width` tokens, carry
        the `grouped` fields, placed as a step's: no array of it is made."""
        def made() -> Admission:
            return admission_of({name: jnp.zeros((rows * self.groups, *held.shape), held.dtype)
                                    for name, held in self._carries(width, grouped).items()}, grouped)

        def shaped(leaf: jax.ShapeDtypeStruct, placed: jax.sharding.Sharding | None) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=placed)

        admission = jax.tree.map(lambda leaf: shaped(leaf, self._admitted), jax.eval_shape(made))
        # Off a mesh the host's arrays lie on no device of their own; the keys do (`_row_keys`).
        return admission if self._admitted is not None else dataclasses.replace(
            admission, keys=shaped(admission.keys, self._keyed_on))

    def _admit(self, pending: list[list[tuple[int, Row]]], admitted: AdmittedSize) -> Admission | None:
        """This step's admission of the `pending` pieces (`_seated`), at the size every process agreed on
        (`_sized`), None for no rows: padded to the fewest rows that hold every group's pieces, not to the
        whole admission, so a request arriving alone prefills one row. The admission's rows come group by
        group, as the slots do, and each names its slot within its group."""
        if not (share := admitted.rows):
            return None
        size, width, capacity = self.slots // self.groups, admitted.piece.width, self.capacity
        # This process's rows of the admission, its groups' in order (`local_groups`).
        chosen = [(position * share + index, slot, row) for position, group in enumerate(self._local)
                  for index, (slot, row) in enumerate(pending[group][:share])]
        ends = {slot: self._next_piece(row).end for _, slot, row in chosen}
        for _, slot, row in chosen:
            row.due, row.cut = self._due(row, ends[slot]), None
        count = share * len(self._local)
        held = {name: np.full((count, *field.shape), field.fill, field.dtype)
                for name, field in self._carries(width, admitted.fields).items()}
        keys: list[jax.Array | np.ndarray] = list(held.pop("keys"))
        seeds = np.zeros((count,), np.int64)
        seeded = np.zeros((count,), bool)
        folds = np.zeros((count,), np.int32)
        continuations = np.zeros((count,), np.int32)
        for index, slot, row in chosen:
            piece = row.prompt[row.prefilled:ends[slot]]
            at = slice(width - len(piece), None)
            held["tokens"][index, at], held[VALIDITY_FIELD][index, at] = piece, True
            for name, groups in row.groups.items():
                held[name][index, at] = groups[row.prefilled:row.prefilled + len(piece)]
            held["slots"][index], held["budgets"][index] = slot % size, row.budget
            folds[index], continuations[index] = row.fold, row.continuation
            if isinstance(row.seed, int):
                seeds[index], seeded[index] = row.seed, True
            else:
                keys[index] = row.seed
            table = self.rows.table(row)
            held["tables"][index, :len(table)] = table
            if isinstance(self.rows, PagedRows) and not row.synced:
                # Its first piece since it was seated goes on from the pages it shares.
                self.prefix_hits += row.prefilled
            # The admission writes the row's table whole.
            row.synced = len(table)
            held["cursors"][index], held["ran"][index] = row.prefilled, row.ran
            row.prefilled = row.ran = row.prefilled + len(piece)
            self._book_capture(slot, row)
            final = held["final"][index] = row.prefilled == len(row.prompt)
            # Its history its prompt and every draw, a waiting one's last (`Row.unfed`) among them.
            history = row.prompt if row.unfed < 0 else np.append(row.prompt, row.unfed)
            held["history"][index, capacity - len(history):] = history
            held["history_valid"][index, capacity - len(history):] = True
            # A preempted row draws on from its draws (`_preempted`), its grammar where they left it.
            held["steps"][index], held["pending"][index] = row.resumed + (row.unfed >= 0), row.unfed
            if final and row.resumed and self.grammar is not None:
                held["automatons"][index] = self._automaton(row.tokens)
            held["adapters"][index] = row.adapter
            if row.acceptance is not None:
                held["acceptance"][index] = row.acceptance
            if row.passes is not None:
                held["passes"][index] = row.passes
            if row.context is not None:
                held[CONTEXT][index, :len(row.context)] = row.context
                held[CONTEXT_LENGTHS][index] = len(row.context)
            if final:
                self.rows.prefilled(row)
        drawn = self._row_keys(keys, seeds, seeded, folds, continuations)
        return admission_of({**self._named(held), "keys": drawn}, admitted.fields)

    def _row_keys(self, keys: Sequence[jax.Array | np.ndarray], *rows: np.ndarray) -> jax.Array:
        """The keys of an admission's rows on this process (`row_keys`), placed as the admission is: made in
        the server's own context but for its mesh, as each process makes its own rows', and as they are
        compiled ahead (`_compiled_for`). `keys` lie wherever their requests put them, or on the host: each
        goes to one device first, so every mix of them is one program's, and the host waits for none, given
        or made (`_placed`), so a key still being computed holds no call back."""
        with self._context(), jax.set_mesh(None):
            made = row_keys(jax.device_put(tuple(keys), self._keyed_on), *rows, self.prng)
            return self._placed([made])[0]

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

    def _named(self, local: Mapping[str, np.ndarray]) -> dict[str, jax.Array]:
        """`local`'s arrays placed as an admission's are (`_placed`), by their names."""
        return dict(zip(local, self._placed(list(local.values())), strict=True))

    def _placed(self, local: Sequence[np.ndarray | jax.Array]) -> list[jax.Array]:
        """This process's rows of an admission's arrays placed as the admission is (`_admitted`): every row
        where one process holds the mesh, and on a mesh over several, the admission's global arrays made
        of each process's rows. A device's array goes from it to the others, never through the host."""
        if not self.pooled:
            return jax.device_put(list(local), self._admitted)
        assert self._admitted is not None, "a server over several processes is on a mesh"
        return [jax.make_array_from_process_local_data(self._admitted, leaf) for leaf in local]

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
        error, draws = jax.tree.map(held_here, self._pending)
        self._pending = None
        try:
            error.throw()
        except BaseException as failure:
            self.fail(failure)
            raise
        now = time.perf_counter()
        drew: dict[int, Row] = {}
        for step in range(0 if draws is None else draws.drawn.shape[0]):
            for slot, row in list(self._rows.items()):
                kept = np.flatnonzero(draws.drawn[step, slot])
                if not len(kept):
                    continue
                if row.ticket.first is None:
                    row.ticket.first = now
                row.tokens.extend(int(token) for token in draws.token[step, slot, kept])
                row.unfed = row.tokens[-1] if draws.pending is not None and draws.pending[step, slot] else -1
                row.acceptance = None if draws.acceptance is None else draws.acceptance[step, slot]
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
                    row.streamed()
                    self._finish(row, terminated=bool(draws.ended[step, slot]))
        for row in drew.values():
            row.held = min(row.held, len(row.asked) + len(row.tokens) + self.written)
            row.streamed()

    def _kept_history(self, slot: int, row: Row) -> None:
        """A finished row's history named for a later prompt that continues it (`PagedRows.finished`): its
        prompt and every draw its cache holds, every one but its last, which no step fed (a stopped row
        feeds nothing more, `Slots`); and its state there booked for the next call to keep, its slot held
        until then."""
        history = np.concatenate([row.asked, np.asarray(row.tokens[:-1], row.prompt.dtype)])
        entry = self.rows.finished(row, history)
        if entry is not None:
            # The stopped slot is fed nothing more; seated again once the next step has kept its state.
            self._captures = without(self._captures, entry)
            self._finished = [*without(self._finished, entry), (slot, entry)]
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


def _nothing() -> None:
    """No engine to wake."""
