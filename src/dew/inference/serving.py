"""Continuous batching for text: a slot scheduler over one resident KV cache.

`TextGeneration` runs a batch as one program, so its rows share a prompt
width and a budget and nothing joins until it returns. `Server` keeps the
cache instead: `slots` rows of `capacity` cache slots, refilled from a queue.
One jitted step prefills the prompts admitted with it
into their rows and draws one token for every occupied row, or, where the
task speculates (`Speculative`), drafts, verifies and emits a block in every
occupied row, its prompts prefilled apart; a step that admits none runs
`decode_steps` iterations in one program. A row leaves on EOS or at its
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
are the fewest power-of-two rows that hold them (`padded_count`) at a
`SHAPE_BUCKETS` width capped at the capacity, so a server compiles one
program per prompt bucket plus the decode-only one. Where every layer reads
the tokens before it from the cache, or hands its row's state on from one
piece of a prompt to the next in a step (`Server._lane_refusal`), the
prompts lie end to end instead, in lanes of `LEAST_PIECE` tokens, a power of
two of them a step, one that does not fit going on in the next step: only a
prompt's last lane is padded, however unlike the prompts are in length.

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
pages as its draws reach them, as vLLM's blocks are taken, so a short request
holds a short row; where the pool has none left the row seated last is
preempted, which prefills its prompt and draws again and draws on from them.
The pool is opened whole, at the pages its caller names or as many as its rows
could come to, held to two thirds of the devices' room (`PagedKV.pages`). A
decoding step reads its rows to the power of two their slots reach
(`Dense.reach`), so a short context reads, scores and attends that much of
the cache. A prompt can
then prefill in pieces while the other rows draw (`chunk`, which a dense
cache takes too where the step is mixed), and start from the pages of a
prefix an earlier request wrote (`prefix_cache`), which those of a caller's
session keep until it is closed (`submit`'s `session_id`). A grammar
policy carries each row's automaton beside its cache. `DenseRows` and
`PagedRows` are the host sides of a cache, `Dense` and `Paged` the step's
admission.

This module is the host's scheduler: which rows go in a step. What sizes a
step comes in is `dew.inference.serving_sizes`'s, which of them are compiled
over the cache and what each takes of the devices
`dew.inference.serving_programs`'s. The device records and the steps
themselves live in `dew.inference.serving_kernel`, and the packing of the
weights a decode step reads in `dew.nn.projections`.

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
import weakref
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.experimental import checkify
from jax.sharding import Mesh
from jax.typing import ArrayLike

from dew._coordination import first_ready, spanned, together, within
from dew._hashing import array_fingerprint
from dew._interrupts import interrupts_firm, interrupts_held, interrupts_held_but
from dew._records import JSON
from dew._rime.rows_dispatch import target_sm
from dew._waits import Notice
from dew.batch import COORDINATES_FIELD, POSITIONS_FIELD, VALIDITY_FIELD, Settled, Variables
from dew.collective import pinned
from dew.distributed.held_rows import HeldRows
from dew.inference.engine import Waiting, admitted, checked, reloaded, settled, zero_padded
from dew.inference.pages import Transfers
from dew.inference.prefix_store import Kind, Opening, store_identity
from dew.inference.serving_apart import PrefillMesh
from dew.inference.serving_caches import (
    DenseKV as DenseKV,
    PagedKV as PagedKV,
    ServedCache,
    served_rows,
    unserved_modes,
)
from dew.inference.serving_kernel import (
    Admission,
    AdmittedSize,
    Held,
    Piece,
    Told,
    entry_shapes,
    joined,
    mixed_refusal,
    opened_in,
    page_shapes,
    split_donated,
    state_store,
)
from dew.inference.serving_keys import row_seed
from dew.inference.serving_moves import (
    Places,
    abstract,
    by_group,
    call_bytes,
    call_shapes,
    held_by_all,
    held_here,
    row_groups,
    without,
)
from dew.inference.serving_programs import Programs
from dew.inference.serving_requests import own_passes, request_context
from dew.inference.serving_room import Fit, Lacking, cut_piece, shorter
from dew.inference.serving_rows import (
    NextPiece,
    PagedRows,
    Row,
    Rows,
    Shared,
    Ticket,
    admission_of,
    admitted_writes,
    group_spans,
    padded_count,
    padded_counts,
    piece_end,
    shared_fields,
)
from dew.inference.serving_sizes import LEAST_PIECE, Step, StepSizes, reads_to_reach
from dew.inference.tasks import Processor, TextGeneration, generation_budget, prepared_inputs, shape_bucket
from dew.interop.drawn import held_tables
from dew.layout import laid_coordinates, token_positions, token_validity
from dew.lora import adapter_names
from dew.nn.backbones.layer_names import Stacked, restaged, stacked_by_stage, stage_count, stored_layers
from dew.nn.cross_attention import CrossBlocks
from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS, ModelInputs, host_token_rows, mesh_of
from dew.nn.kernels.generation import Choice
from dew.nn.kernels.options import owned_program, shapes_of
from dew.nn.kernels.selection import forced
from dew.nn.kv_cache import GROUPS, ROUNDING_KEYS, ROW_CURSORS, SCALES, TABLE, leaf_name, pooled_in
from dew.nn.numerics import Numerics
from dew.nn.progress import END, Progress
from dew.nn.projections import Members, pack_projections, packed_layout
from dew.nn.protocols import (
    BlockDrafting,
    CrossAttending,
    DerivesServedTables,
    LaneStates,
    ProjectionGroup,
    StagedStacks,
)
from dew.nn.visibility import with_served_blocks
from dew.sampling.decoding import Finishing, LogitsTransform, StopStrings
from dew.sampling.guided import Grammar
from dew.sampling.strategies import Sample, Speculative, Survival
from dew.sampling.text import (
    Generation,
    Sampling,
    check_inputs,
    decoded_rows,
    drafting_cache,
    drafting_depths,
    refuse_closed_holes,
)

Prompt = str | Sequence[int] | ArrayLike | ModelInputs
"""One request: text for the processor, one row of token ids, or one prepared row."""


_log = logging.getLogger(__name__)


class _InFlight(NamedTuple):
    """A step's call whose draws no step has read yet: its device checks, its draws, each row it `ran` by its
    place in them, with the seat it ran in, as a row may move or be seated again before they are read, the
    `step` it is and when its launch began (`launched`)."""

    error: checkify.Error
    told: Told
    ran: list[tuple[int, Row, int]]
    step: Step
    launched: float
    start: int
    """Iterations dispatched before the call. A row can finish at any iteration within it."""
    sure: Mapping[int, int]
    """The draws each row takes in the call at least, by its seat, unless a criterion ends it sooner: one an
    iteration it draws in."""


def drafted_tables(model: nn.Module, sampling: Sampling) -> Callable[[Variables], Variables] | None:
    """What a server derives once a snapshot of its weights for the drafts its policy draws by
    (`DerivesServedTables`), compiled through Dew's compile point (`owned_program`): the model's, where its
    strategy drafts each block by the model's own drafter (`Speculative` over none of a loop's passes); None
    where it draws otherwise (the row-wise sampler, a draft of a loop's first passes), which reads none."""
    strategy = sampling.strategy
    if not (isinstance(model, DerivesServedTables) and isinstance(strategy, Speculative)
            and strategy.block > 1 and strategy.draft_passes is None):
        return None
    derive = model.served_tables()
    return None if derive is None else owned_program(derive)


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

    Build one with `from_task`. `admission` names the prompts one step
    prefills at most. A request whose prompt and budget do not fit the capacity is
    refused at `submit`, with the error `TextGeneration` raises for a request
    over the model's context. Over a mesh, the slots and the admission split
    evenly over the groups of rows, and so do the pages of a paged pool. The
    server holds the weights its task's generations read (`TextGeneration.placed`,
    at their decoding storage, `dew.interop.weights.decoding_storage`), to which
    `reload` casts the weights it is handed.
    """

    _batched = False
    """Whether a repeatable server's requests are one batch while it falls idle between them (`batch`)."""
    _halted = False
    """Whether the last step found nothing to run on any process the server spans, and work left on some: the
    next waits for one of them to have something (`wait_for_reads`)."""

    def __init__(self, model: nn.Module, variables: Variables, processor: Processor | None, *,
                 sampling: Sampling, transforms: tuple[LogitsTransform, ...], stopping: Finishing,
                 grammar: Grammar | None, rows: Rows, slots: int, capacity: int, admission: int | None,
                 default_budget: int | None, max_length: int | None, decode_steps: int,
                 prefix: int | Literal["prompt"] | None = None, precision: Numerics | None = None,
                 progress: Progress = END, prefill_mesh: Mesh | None = None, n: int = 1,
                 repeatable: bool = False) -> None:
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
        self.slots, self.capacity, self.admission = slots, capacity, slots if admission is None else admission
        if slots % self.groups or self.admission % self.groups:
            raise ValueError(f"slots ({slots}) and admission ({self.admission}) must divide by the "
                             f"{self.groups} groups the mesh splits rows into")
        if type(self.admission) is not int or not 1 <= self.admission <= slots:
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
        self.default_budget, self.max_length = default_budget, max_length
        self.prefix: int | Literal["prompt"] | None = prefix
        # Its rows' keys' PRNG implementation.
        self.decode_steps, self.steps, self.prng = decode_steps, 0, rows.placement.prng
        self._waiting: Waiting[Row] = Waiting("the server stopped after a device check failed")
        """The requests waiting for a slot."""
        self.arrived: Callable[[], None] = _nothing
        self._stirred, self._woken = Notice(), Notice()
        """Set by a submission, a withdrawal or a reload (`_stir`): the first cleared as each step begins, the
        second set as each read ends too, for whoever waits to look again (`wait_for_reads`)."""
        self._reads: tuple[Row, ...] = ()
        """The requests a last step with nothing to run left its prefix store at work for (`awaiting`)."""
        self.admitting: Callable[[], contextlib.AbstractContextManager[None]] = contextlib.nullcontext
        self._rows: dict[int, Row] = {}
        self._pending: _InFlight | None = None
        """The call in flight, whose draws the next step reads (`_settle`)."""
        self.rows, self.grammar = rows, grammar
        self.prefix_hits = 0
        """The number of prompt tokens served from shared prefix pages instead of prefilled."""
        self.preempted = 0
        """The rows preempted so a row seated before them drew on in their pages (`_grown`), each prefilled
        again with its draws and drawing on from them."""
        plan = rows.placement.plan
        self.survival = None if plan is None else Survival.of(
            plan.block, np.zeros(0, np.int32), np.zeros(0, np.int32), 0)
        """What became of the blocks this process's rows took since the server was made, at each place of one
        (`dew.sampling.strategies.Survival`), none a row lost as it was preempted or withdrawn; None where
        rows sample a token a step."""
        self._seats = 0
        """Rows seated so far, each row's place among them its `Row.seat`."""
        self.sizes = StepSizes(rows, capacity, self.admission // self.groups, decode_steps,
                               reaches=reads_to_reach(model, rows), apart=prefill_mesh is not None,
                               group=slots // self.groups, repeatable=repeatable,
                               spreads=admission is None and not repeatable)
        """The sizes its steps come in."""
        self.programs = Programs(
            model, variables, self.sizes, slots=slots, pad_id=self.pad_id, head=sampling.head,
            transforms=transforms, stopping=stopping, grammar=grammar, progress=progress, precision=precision,
            mesh=self.mesh, context=None if self.cross is None else (
                self.cross[0].context_length, *self.cross[1:]),
            apart=None if prefill_mesh is None else PrefillMesh(prefill_mesh, self.mesh, variables,
                                                                self._held_tables),
            tables=drafted_tables(model, sampling))
        """What it compiled over its cache, and runs."""
        self.prefill_mesh, self._local = prefill_mesh, self.programs.local
        self.pooled = self.programs.pooled
        """Whether the server's mesh spans several processes, which step it together (`run`, `step`), every
        step agreed among them (`Programs.agreed`); an `Engine` steps a server of one process."""
        with self.programs.context():
            self._hold_layout(model, variables)
            model, shapes = self.programs.fitted(model, variables)
        # Every step traced under the room `fitted` sized, which `Programs.context` binds as it is entered.
        with self.programs.context():
            self.model = model
            held = {leaf_name(path) for path, _ in
                    jax.tree_util.tree_leaves_with_path(shapes.decoder.cache)}
            self.group_fields = frozenset(name for name, leaf in GROUPS.items() if leaf in held)
            """The group fields some layer reads whole (`dew.nn.kv_cache.GROUPS`), whose groups its cache
            keeps beside the keys: the ones a served prompt's slot beside its tokens."""
            self.keyed = ROUNDING_KEYS in held
            """Whether a layer's decode cache holds its rows' rounding keys (`dew.nn.kv_cache.ROUNDING_KEYS`),
            so a prompt's state follows its request's key, which then names its prefix too (`_prepared`)."""
            # None selects the one mixed forward (`serving_kernel._mixed_forward`).
            self.mixed_refusal = ("its prompts prefill on a mesh of their own" if prefill_mesh is not None
                                  else mixed_refusal(model, shapes, rows.placement))
            """Why the admitting step prefills in a separate forward, or None when it runs one mixed forward.

            The mixed forward covers each row's last draw and the admitted
            prompts in one pass, so the projections read their weights once.
            """
            if self.mixed_refusal is None:
                self._mix(shapes.decoder.cache, variables)
            else:
                _log.info("the admitting step prefills in a forward of its own: %s", self.mixed_refusal)
            self.programs.open(model, shapes, self._handed)
            self._open()
            self.programs.open_movers(self._state_shapes)

    @property
    def _handed(self) -> Variables:
        """The weights served and the tables the model derived of them (`Programs.tables`), as every call
        reads them."""
        return {**self.variables, **self.programs.tables}

    @property
    def progress(self) -> Progress:
        """The run's progress a model that reads one draws at, moved by `reload` with the weights."""
        return self.programs.progress

    def prepare(self, prompts: Iterable[int | Prompt] = ()) -> None:
        """Compile now what serving would wait on as it met it: the decoding step, and the admitting step for
        `prompts`, each a count of tokens or a prompt as `submit` takes it, seated alone and as many as a step
        seats of a burst that fills the server (`serving_sizes.Padding`), prompts of each length in turn.
        Where prompts prefill in a forward of their own (`StepSizes.two_forwards`) it compiles counts between
        those too, each a quarter of the next: a wave smaller than a burst then runs in a step of about its
        size, neither a prompt a step nor padded to the burst's.
        They read every slot of every row and feed each its widest reachable block, so a step waits on no
        compile, however far its rows draw and however many come together. A step that reads fewer slots, runs
        fewer rows or seats another number compiles behind them once they have spent as long in its place as
        its compile takes (`serving_sizes.Padding`). A repeatable server, whose steps run what their batch
        alone takes, waits for each: it compiles every one here. What a step compiles for is a
        prompt's length and whether it carries image or block groups: name one of each that matters, a
        program each. A request with a count of passes of its own still compiles at its first step.
        Prefills on a mesh of their own compile too, and none runs. Serialize it with `step`, as `reload` is;
        over several processes every process prepares alike, as one operation (`together`)."""
        def compiled() -> None:
            named = [np.zeros(prompt, np.int32) if isinstance(prompt, (int, np.integer)) else prompt
                     for prompt in prompts]
            self._prepare_rows([self._prepared(prompt, 0, 0, 0) for prompt in named])

        with within(self.programs.processes):
            together("a server's preparation", compiled)

    def _prepare_rows(self, rows: Sequence[Row]) -> None:
        """Prepare the admissions for these prompts, including a reload's actual replay lengths."""
        self.programs.drained()
        paged = self.rows if isinstance(self.rows, PagedRows) else None
        # Each process has read prompts of its own: where these may part from them is `_pieces`' (`reaches`).
        kept = [() if paged is None else paged.boundaries(row) for row in rows]

        def pieces(row: Row, ends: Sequence[int], *, fitted: bool, alone: bool = False) -> dict[Piece, int]:
            return self._pieces(row, reaches=len(row.prompt) if self.reuses_prefixes else 0, kept=ends,
                                fitted=fitted, alone=alone)

        def admitted(fitted: bool) -> dict[AdmittedSize, Iterable[Held]]:
            """The steps of each prompt's pieces, where `fitted` as serving would cut them in the room the
            devices have now, beside rows that draw and beside none, whose step runs them alone."""
            lane = self.sizes.lane
            if (lane is not None and not self.sizes.recurrent and self.rows.chunk is None
                    and not any(row.groups for row in rows)):
                return self._lanes_taken([len(row.prompt) for row in rows])
            padded = self.sizes.admitted([
                (row, pieces(row, ends, fitted=fitted, alone=alone))
                for row, ends in zip(rows, kept, strict=True)
                for alone in {False, fitted and (self.sizes.iterates or self.sizes.two_forwards)}])
            if lane is not None:
                # Staggered arrivals can pair an opening chunk with the tail of an earlier one.
                # Even one prepared prompt then needs a program for unlike pieces.
                widths = {size.piece.width for size in padded if not size.fields}
                if widths and max(widths) >= lane and (
                        not self.sizes.recurrent or len(widths) > 1 or self.reuses_prefixes
                        or any(len(row.prompt) > max(widths) for row in rows)):
                    padded.update(self._lanes_taken(sorted(widths)))
            return padded

        # What the room is judged by compiles at once, before each is judged in turn: one prompt's steps, and
        # two's where every number compiles.
        judges = 2 if self.sizes.repeatable else 1
        self.programs.judged(size for size in admitted(fitted=False) if size.rows <= judges)
        sizes = admitted(fitted=True)
        coming: Counter[int] = Counter()
        if self.sizes.two_forwards:
            # How many prompts of a burst that fills an admission, the named in turn, have a piece of each
            # width.
            widths = [{piece.width for piece in pieces(row, ends, fitted=True)}
                      for row, ends in zip(rows, kept, strict=True)]
            coming.update(width for each in itertools.islice(itertools.cycle(widths), self.admission)
                          for width in each)
        fitting: list[AdmittedSize] = []
        for _, more in itertools.groupby(sorted(sizes, key=lambda size: (size[1:], size.rows)),
                                         key=lambda size: size[1:]):
            fits: list[AdmittedSize] = []
            if not self.sizes.repeatable:
                # One prompt, and the most the devices have room for of what a full burst's steps take.
                one, *_ = every = self._in_a_burst(list(more), coming)
                if (most := self.programs.fitting(every[::-1])[0]) is not None:
                    counts = {one.rows, most.rows}
                    if self.sizes.two_forwards:
                        counts |= {padded_count(most.rows >> shift, self.sizes.share)
                                   for shift in range(0, most.rows.bit_length(), 2)}
                    fitting += [size for size in every if size.rows in counts]
                continue
            # As many rows as a step has room for, worked up to from one as a step does.
            for size in more:
                if self.programs.fitting([size, *reversed(fits)])[0] != size:
                    break
                fits.append(size)
            fitting += fits
        self.programs.prepare({size: sizes[size] for size in fitting})

    def _mix(self, cache: Mapping, variables: Variables) -> None:
        """Run each admitting step as one mixed forward of `variables` over the rows' `cache`, its prompts in
        lanes where they may lie so (`_lane_refusal`)."""
        self.rows.placement = dataclasses.replace(self.rows.placement, mixed=True)
        if (refused := self._lane_refusal(cache, variables)) is not None:
            _log.info("an admitting step pads its prompts to one width: %s", refused)
            return
        self.sizes.lane = LEAST_PIECE
        self.rows.placement = dataclasses.replace(self.rows.placement, continuing=True)

    def _lane_refusal(self, cache: Mapping, variables: Variables) -> str | None:
        """Why an admitting step does not lay its prompts in lanes (`StepSizes.lane`), or None: pieces of one
        prompt share a forward only where each layer reads the tokens before a piece from the keys the forward
        writes first, or hands its row's state on from one piece to the next (`LaneStates`), its `cache`
        holding nothing else of a row's, and each query reads its keys where they lie (a work list of Rime's
        decode, `KVStore.attends_rows`): another kernel reads a copy of the row's cache a piece. Prediction
        depths seed their own layers after them, in a call of a row a piece (`_drafting_admitted`), so they
        read the pieces before from the pool alone, whose pages they name alike; a block drafter keeps states
        of a prompt's last tokens besides, which no piece hands on."""
        leaves, pooled = jax.tree_util.tree_leaves_with_path(cache), pooled_in(cache)
        held = {str(leaf_name(path)): leaf.dtype for path, leaf in leaves}
        keys = {"cached_key", "cached_value", *SCALES}
        states = (self.model.lane_states(variables.get("params", {})) if isinstance(self.model, LaneStates)
                  else frozenset())
        self.sizes.recurrent = bool(states & held.keys())
        more = held.keys() - {*keys, TABLE, *ROW_CURSORS, *states}
        # The mixed forward hands the trunk's state on. A drafter seeds its own cache in a
        # separate call over the pieces, so only that call requires keys in a shared pool.
        depths = drafting_depths(self.model, self.rows.placement.plan)
        if depths:
            draft = jax.eval_shape(functools.partial(
                drafting_cache, self.model, batch=self.slots, depths=depths, drafter=False), variables)
            for path, _ in jax.tree_util.tree_leaves_with_path(draft):
                name = str(leaf_name(path))
                if name in states or (name in keys and not pooled(path)):
                    more.add(name)
        reads = target_sm() is not None and forced(Choice.ATTENTION) in (None, "rime") and (
            "cached_key" in held and held["cached_key"].itemsize <= 2)
        refusals = {
            "its caller names the prompts a step takes": not self.sizes.spreads,
            "its drafter drafts a block": isinstance(self.model, BlockDrafting) and self.model.drafts_blocks,
            "it computes a prompt whole": not self._splits,
            f"its layers keep a row's {', '.join(sorted(more))}": bool(more),
            "its attention reads a copy of a piece's row": not reads}
        return next((why for why, refused in refusals.items() if refused), None)

    def _lanes_taken(self, prompts: Sequence[int]) -> dict[AdmittedSize, Iterable[Held]]:
        """The admitting steps `prompts`, each of so many tokens, take where they lie in lanes, and what each
        reads and runs: each prompt's come alone, beside rows drawing in every other slot, and a burst
        come together, in turn, to a server that draws nothing."""
        steps = [([tokens], self.slots - 1) for tokens in {*prompts}]
        if prompts:
            steps.append((list(itertools.islice(itertools.cycle(prompts), self.admission)), 0))
        found: dict[AdmittedSize, Iterable[Held]] = {}
        for alike, drawing in steps:
            counts, _ = self._fewest_lost(
                [list(itertools.accumulate(map(self.sizes.lanes, alike[group::self.groups])))
                 for group in range(min(self.groups, len(alike)))], max(alike), drawing=drawing)
            found[self.sizes.laned(counts[0], counted=False)] = ()
        return found

    def _arranged(self, pieces: Sequence[Sequence[int]], width: int, *, drawing: int, counted: bool
                  ) -> tuple[bool, list[int], int, Callable[[int, int], float] | None]:
        """Choose between whole rows and lanes for a mixed step. Equal-length prompts gain no
        space by handing state from lane to lane. For unlike lengths, compare how long all waiting
        and drawing rows lose, including later pieces, at each layout's best size."""
        lane = self.sizes.lane
        assert lane is not None, "a server that can lay out prompt lanes"
        longest = max(map(max, pieces))
        price = None
        if self.sizes.recurrent:
            rows, cut, loss = self._least_lost(
                pieces, width, drawing=drawing, counted=counted, cuts=self._cuts)
            if loss is None or longest == min(map(min, pieces)):
                return False, rows, cut, loss
            price = loss(rows[0], cut), rows, cut, loss
        counts, lost = self._fewest_lost(
            [list(itertools.accumulate(map(self.sizes.lanes, group))) for group in pieces],
            longest, drawing=drawing)
        if price is not None and price[0] <= lost(counts[0], lane):
            return False, *price[1:]
        return True, counts, longest, lost

    def _fewest_lost(self, ends: Sequence[Sequence[int]], longest: int, *, drawing: int
                     ) -> tuple[list[int], Callable[[int, int], float]]:
        """The counts of lanes a group's share of a step takes of those that wait, the most first, up to the
        one that loses the prompts and the `drawing` rows beside them least between them; and what each
        loses (`serving_sizes.Padding.lost_in_lanes`). `ends` counts each group's lanes up to each of its
        prompts' last. Until steps have been timed an iteration is taken to last as long as the `longest`
        prompt's tokens."""
        lane = self.sizes.lane
        assert lane is not None, "prompts laid in lanes"
        lost = self.programs.padding.lost_in_lanes(ends, drawing, shape_bucket(longest, lane),
                                                   self.sizes.iterations(None))
        counts = padded_counts(max(group[-1] for group in ends))
        fewest = min(counts, key=lambda count: lost(count, lane))
        return [count for count in counts if count <= fewest], lost

    @functools.cached_property
    def _cuts(self) -> bool:
        """Whether a step may cut the prompts it takes where that loses them and the rows beside them less
        (`_least_lost`): where its caller names no `chunk`, and a prompt prefills in pieces in the forward its
        rows draw in."""
        return self._splits and self.rows.chunk is None and self.mixed_refusal is None

    def _least_lost(self, left: Sequence[Sequence[int]], width: int, *, drawing: int, counted: bool,
                    cuts: bool, queued: int = 0
                    ) -> tuple[list[int], int, Callable[[int, int], float] | None]:
        """The numbers of prompts a group's share of a step may take of those with so many tokens `left`, the
        most first, up to the one that loses them and the `drawing` rows beside them least between them; what
        each is padded to, the `width` that holds each one's next piece or, where the step `cuts` them, a
        narrower that loses them less; and what each number at each width loses
        (`serving_sizes.Padding.lost_in_rows`), the `queued` prompts that wait for a later step among them
        where the prompts hold the devices in a forward of their own.

        Every number, and None, where a step takes as many as it may: a server told how many or whose steps
        hang on no clock (`StepSizes.spreads`), and rows at their own counts of a loop's passes (`counted`),
        whose steps compile before them, one a count."""
        counts = padded_counts(max(map(len, left)), self.sizes.share)
        if counted or not self.sizes.spreads:
            return counts, width, None
        # Until steps have been timed an iteration is taken to last as long as the longest prompt's tokens,
        # however far a step cuts them.
        lost = self.programs.padding.lost_in_rows(
            left, drawing, shape_bucket(max(map(max, left)), LEAST_PIECE), self.sizes.iterations(None),
            apart=self.sizes.two_forwards, queued=queued)
        doublings = ((width - 1) // LEAST_PIECE).bit_length() if cuts else 0
        widths = [width, *(LEAST_PIECE << power for power in reversed(range(doublings)))]
        least, rows = min(itertools.product(widths, counts), key=lambda size: lost(size[1], size[0]))
        return [count for count in counts if count <= rows], least, lost

    def _in_a_burst(self, sizes: list[AdmittedSize], coming: Counter[int]) -> list[AdmittedSize]:
        """Of `sizes`, an admission at each count of rows up to as many prompts as come together, the fewest
        first, those up to the count a step of theirs takes (`_least_lost`): of the prompts of a burst, as
        many as are `coming` at their width where a step takes one width of them (`_bucketed`); each, where
        they lie in lanes, as `_lanes_taken` chose them."""
        if sizes[0].laned:
            return sizes
        most, width = sizes[-1].rows, sizes[0].piece.width
        if self.sizes.two_forwards:
            most = min(most, max(1, -(-coming[width] // self.groups)))
        counts, _, _ = self._least_lost([[width] * most], width, drawing=0, counted=sizes[0].counted,
                                        cuts=False)
        return [size for size in sizes if size.rows <= counts[0]]

    def draft_price(self) -> float:
        """What each token of a speculative block past its first adds to a step, as a share of a step of one
        token a row: `Speculative.price` for a task served as this one is. It times both steps with every row
        of this server drawing over a full cache, compiling the one it has not, so a step's launches count
        beside its FLOPs and bytes, each row drafting as many tokens as the step it times is wide. A step
        whose device checks fail prices nothing and raises, the server released, as its cache may hold what
        that step computed: `reload` opens another. No request may wait or run while it does, on any process
        the server spans, and every process prices together. Serialize it with `step`, as `prepare` is."""
        width, _, _ = self.programs.price_window()
        if self._released:
            raise ValueError("a released server holds no cache to time a step over: reload its weights first")
        if not self.idle():
            raise ValueError("a server times its steps to price a draft while it serves nothing: ask it "
                             "before its first request, or once its requests have ended")
        took = []
        for tokens in (1, width):
            seconds, self._resident, self._carried, failed = self.programs.seconds(
                self.sizes.whole._replace(tokens=tokens), self._handed, self._resident, self._carried)
            self._stopped(list(range(self.slots)))
            if failed.get() is not None:
                self.release()
            failed.throw()
            took.append(seconds)
        one, whole = took
        return max(0.0, whole - one) / ((width - 1) * one)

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
        self._resident, self._carried = split_donated(opened_in(self.programs.over.formats)(
            self.model, self.variables, self.pad_id, self.slots, self.capacity, self.rows.placement.plan,
            self.prng, self.programs.types))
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
                                  devices={*self.programs.landing.device_set, *prefilling},
                                  tables=self._held_tables)
        return self.programs.agreed("the prefix store", lambda: store.opening(identity, shapes),
                                    lambda _: None)[0]

    def _use_store(self, opening: Opening | None) -> None:
        """Read and write the prefix store under `opening` from now on, whatever waiting requests read under
        the weights before."""
        if opening is not None:
            opening.store.use(opening)
            # Weakly, so a read under way keeps no server that is dropped.
            opening.store.read_ended = functools.partial(_read_ended, weakref.ref(self))
            for row in list(self._waiting.queue):
                row.looking = row.fetch = None
            self._stir()

    def release(self) -> None:
        """Free what the server holds on its devices between uses, as a rollout engine beside a trainer
        sleeps through the trainer's update (verl's vLLM `sleep`): its cache's pages and row states and its
        copy of the weights, each prefix page forgotten; what it planned and compiled it keeps. Refused while
        a request runs or waits on any process the server spans, every process taking the release together,
        and, as `reload`, not thread-safe against `step` or a request's admission,
        which the caller serializes it with. A released server admits no request until `reload` hands it
        weights, its cache opened anew: an episode collector's served cohorts, one server reloaded with each
        cohort's snapshot (`dew.objectives.rl.EpisodeCollector.cache`)."""
        with interrupts_held(), within(self.programs.processes):
            together("a server's release", self._emptied)

    def _emptied(self) -> None:
        """Let go of what `release` does."""
        # A server over several processes releases with no request on any of them, where one releasing
        # alone beside a process still holding one discarded the buffers their next step reads.
        if not self.idle():
            raise ValueError("a server releases its cache and weights with no request running or waiting on "
                             "any process it spans; settle them (run) first")
        # Each array's shape, dtype and placement alone: the weights' are what `reload` places the next
        # weights by.
        self.programs.bindings.clear()
        self.variables, self.programs.tables = abstract(self.variables), abstract(self.programs.tables)
        if self.programs.apart is not None:
            self.programs.apart.variables = abstract(self.programs.apart.variables)
        self._resident, self._carried = abstract(self._resident), abstract(self._carried)
        self._states = None
        self._places = {}
        self.rows.reloaded()
        self._released = True
        if self.sizes.repeatable:
            self._anew()

    @contextlib.contextmanager
    def batch(self) -> Iterator[None]:
        """Within the block the requests of a repeatable server (`from_task`) are one batch, though it falls
        idle between them: a later one reads the pages an earlier one left, as an episode cohort's turns
        read their histories'. It begins as a batch does, refused while a request runs or waits, every
        process the server spans entering it together. Any other server's requests share what is there in a
        block or out of one."""
        if not self.sizes.repeatable:
            yield
            return
        batched = self._batched

        def begun() -> None:
            if not self.idle():
                raise ValueError("a batch begins with no request running or waiting on any process its "
                                 "server spans; settle them (run) first")
            self._anew()
            self._batched = True

        # Its end armed before it begins, whatever ends it: a batch left standing begins no later one anew.
        try:
            with interrupts_held(), within(self.programs.processes):
                together("a server's batch", begun)
            yield
        finally:
            self._batched = batched

    def _anew(self) -> None:
        """Begin a batch of a repeatable server, no row seated, from what it opened with: no page named by an
        earlier prompt and every page free in one order."""
        self._seated_again()
        if isinstance(self.rows, PagedRows):
            self.rows.restarted()

    def idle(self) -> bool:
        """Whether no request waits or runs, and no call's draws wait to be read (`busy`), on any process the
        server spans: on a mesh over several, every process asks together and hears every one's answer."""
        return not any(self.programs.agreed("serving idle", lambda: self.busy, bool)[1])

    @property
    def released(self) -> bool:
        """Whether the server holds no cache and no weights (`release`) until `reload` hands it some."""
        return self._released

    def _keep_states(self) -> None:
        """Open the store of row states a shared prefix is read with, where the rows keep state beside
        their pages (`PagedRows.stateful`), and the host tiers' stores, every entry free: its slots and
        entries are padded to fixed sizes. The programs that move them are the server's
        (`Programs.movers`)."""
        self._states: Variables | None = None
        """What a prefix keeps of its row (`prefix_rows`), each leaf's slot axis holding the groups' `States`
        entries, placed as the slots are; None where rows keep none."""
        self._restores: list[tuple[int, int]] = []
        """The (slot, entry) pairs the next call restores before it runs: rows seated after a prefix, up
        to every slot, whether or not their first piece goes in that call."""
        self._captures: list[tuple[int, int]] = []
        """The (slot, entry) pairs whose state the last call left at a kept boundary."""
        self._dropped: Counter[Ticket] = Counter()
        """Each request cancelled while it waited whose continuations are not all dropped yet: how many are
        (`_seat`)."""
        self._gathering: dict[Ticket, dict[int, Generation[np.ndarray]]] = {}
        """Each request drawing several continuations whose rows are not all finished: their generations
        by continuation (`_finish`)."""
        self._finished: list[tuple[int, int]] = []
        """The (slot, entry) pairs keeping a finished row's state at its history's end (`PagedRows.finished`),
        which the next step keeps before anything reads or moves an entry: a continuation it seats restores
        that entry, so the capture comes first."""
        self._holding: set[int] = set()
        """The slots of finished rows whose state `_finished` keeps, seated again once it has."""
        self._served: list[tuple[int, int, int, int]] = []
        """What the ledger of the steps' costs is still to hear of rows that ended (`Padding.served`)."""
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
            self._states = jax.tree.map(
                lambda leaf: jnp.zeros(leaf.shape, leaf.dtype, device=leaf.sharding),
                state_store(joined(self._resident, self._carried).decoder, rows.states * self.groups))
        self._state_shapes = None if self._states is None else shapes_of(self._states)
        """The store's shapes, which its programs are made and compiled for: a step donates the store itself,
        which a compile beside it could read as it goes."""
        self._places: dict[Kind, Places] = {}
        """The host's side of the copies the pool's pages and the row states' entries make off the device and
        back (`_copied`); empty for whole rows."""
        if isinstance(rows, PagedRows):
            page = page_shapes(self._resident, self._carried, 1)
            moving: dict[Kind, Variables] = {"page": call_shapes(page, rows.width, call_bytes())}
            if self._state_shapes is not None:
                moving["state"] = call_shapes(entry_shapes(self._state_shapes, 1), rows.states, call_bytes())
            self._places = {kind: Places(kind, self.groups, self._local, shapes, rows.pages[0].store)
                            for kind, shapes in moving.items()}
            for part in rows.pages:
                part.batch = jax.tree.leaves(moving["page"])[0].shape[0]

    def _pieces(self, row: Row, *, start: int = 0, reaches: int = 0, kept: Sequence[int] = (),
                fitted: bool = False, alone: bool = False) -> dict[Piece, int]:
        """The pieces `row`'s prompt prefills in from its token `start` on, each ending where a step's does
        (`piece_end`), at the boundaries `kept` past which its state is kept among them
        (`PagedRows.boundaries`), and, where pages computed before may hold any of its tokens up to `reaches`,
        from each page's end there, and to each where it may part from them (`Pages.parting`); each size by
        its earliest end, which tells whether a piece may run alone (`Dense.alone`). Each is cut, where
        `fitted`, to what the devices have room for now of the step that runs it, `alone` where it may."""
        length, rows, spans = self.sizes.replay_extent(len(row.prompt)), self.rows, group_spans(row.groups)
        if length > len(row.prompt) and reaches:
            # On replay, any later page can end a prefix or keep its state. The original prompt's
            # last full page is no longer a fixed boundary.
            reaches, kept = length, ()
        begins = {start}
        page = None
        if isinstance(rows, PagedRows):
            size = rows.pages[0].size
            begins |= {end for end in range(size, min(length, reaches + 1), size) if end > start}
            if rows.stateful:
                page = size
        fields = tuple(sorted(row.groups))

        pieces: dict[Piece, int] = {}

        def sized(begin: int, ends: Callable[..., int]) -> int:
            end, pad = ends(), rows.chunk or 0
            while True:
                piece = self.sizes.piece([(begin, end, pad)])
                size = AdmittedSize(1, piece, fields, row.passes is not None,
                                    alone and self.sizes.alone(drawing=False, final=end == length))
                fits, known, _ = self.programs.fitting([size]) if fitted else (size, {}, None)
                if fits is not None or (cut := shorter(size, ends(cut=1) - begin, known)) is None:
                    pieces[piece] = min(pieces.get(piece, end), end)
                    return end
                pad = cut_piece(ends, begin, end, cut)
                end = ends(cut=pad)

        def ends(begin: int, kept: Sequence[int], *, shares: bool = False) -> Callable[..., int]:
            return functools.partial(piece_end, length, begin, chunk=rows.chunk, spans=spans, kept=kept,
                                     least=rows.least(shares) if self._splits else length)

        def endings(begin: int, end: int, *, page: int | None = None) -> None:
            """A piece may end at a shared page, or anywhere among the draws folded into a
            preempted prompt. At each width and prefill reach only its earliest end matters."""
            stride = page or 1
            boundary = ((begin // stride + 1) * stride if page else max(begin + 1, len(row.prompt)))
            while boundary < end:
                piece = self.sizes.piece([(begin, boundary, rows.chunk or 0)])
                if pieces.get(piece, length) > boundary:
                    if page:
                        part = ends(begin, (boundary,))
                        if part() != boundary:  # A group of tokens spans this boundary.
                            boundary += stride
                            continue
                        sized(begin, part)
                    else:
                        pieces[piece] = boundary
                through = min(begin + piece.width, piece.slots or end)
                boundary = (through // stride + 1) * stride

        met: set[tuple[int, bool]] = set()
        for begin in begins:
            # Past pages it shares, unless its slot holds its drafter's states after them (`Row.ran`).
            shares = begin > row.ran and page is None
            while begin < length and (begin, shares) not in met:
                met.add((begin, shares))
                end = sized(begin, ends(begin, kept, shares=shares))
                if page is not None:
                    endings(begin, min(end, reaches + 1), page=page)
                if end > len(row.prompt):
                    endings(begin, end)
                begin, shares = end, False
        return pieces

    @classmethod
    def from_task(cls, task: TextGeneration, *, slots: int, capacity: int,
                  admission: int | None = None, cache: ServedCache | None = None, chunk: int | None = None,
                  decode_steps: int = 1, prefill_mesh: Mesh | None = None,
                  repeatable: bool = False) -> Server:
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
        as its draws reach them, and no prefix cache. A row that needs a page
        the pool has none left of preempts the one seated last, which runs again
        from its prompt and draws and draws on as it would have; a step reads
        its rows to the power of two their slots reach (`Dense.reach`).
        `chunk` prefills a prompt in pieces of at most that many tokens, one
        piece a step, so a long prompt does not stall the rows beside it. It
        also works over a dense cache where the admitting step is mixed.

        A paged cache's prefix cache (`PagedKV.prefix_cache`) lets a request
        reuse the pages of a prompt prefix an earlier request computed; by
        default it is kept wherever the layout pages and the server can reuse a
        prefix (the rows prefill on the server's own mesh, and the model
        computes a prompt split as it computes it whole,
        `Serving.split_prefill_refusal`), a request drawing what it draws
        without it; rows drafting with prediction depths share a page where the
        tokens their depths read past it agree too. Where the model keeps a
        row's own state beside its pages (a recurrent mixer's memory, latent
        attention's index keys), a reused prefix is read with the state its
        prompt left at its end: each group keeps `prefix_states` of them, taken
        at a prompt's deepest shareable page boundary, at the one where it
        parts from the prompts before it, and every `prefix_state_every` pages,
        a piece cut to end there, and a request reuses pages as deep as a state
        is kept (`dew.inference.pages.States`). `host_pages` keeps that many
        prefix pages in host memory, split over the groups: a cached page the
        pool reclaims goes to the host first, and a prompt that shares it reads
        it back into a fresh page as it waits for a slot, or before its prefill
        (`dew.inference.pages`), so a prefix cache holds more than the device's
        pages. Where rows keep a state beside their pages, a state giving way
        goes to the host too, as many states as the bytes of `host_pages` pages
        hold. A request may name the session it goes on (`submit`'s
        `session_id`), whose pages give way after every other's until
        `close_session`.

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
        groups must divide the slots and the admission. A step prefills as many
        of the prompts waiting as `admission` names and as its devices have
        room for its workspace beside the weights and the cache. Where it names
        none, a step takes as many, and as much of each, as lose them and the
        rows that draw beside them least, waiting for their first and last
        tokens, by the seconds the server's own steps have taken (`_sized`):
        fewer at once than would end a burst of one-token requests soonest,
        which `admission=slots` does. A prompt one row of which passes the room prefills in pieces. The
        model decodes its stack and sequences whole on a
        mesh with a stage or sequence axis (`dew.nn.sharding.whole`). On a
        mesh over several processes each process seats and reads its own
        groups' rows and the pool steps the server together (`run`).

        `decode_steps` is the iterations a call that admits no prompt runs, one
        loop on the device, so the host launches once per call. One that
        admits prompts runs one, so slots fill, and first tokens are read, as
        fast at any value. Requests are seated, and draws read, only at call
        boundaries, so a request waits up to that many iterations for its slot
        and its tokens stream that many at a time. The draws are the same for
        any value. More pay off where the host's launches leave the devices
        idle, as across an NVLink pair at 128 slots
        (docs/concepts/inference.md), and not on one GPU that is already busy
        (docs/performance.md).

        `repeatable` steps each batch (the requests until the server is idle, or a `batch`) as a new server
        would, each new step waiting for its compile, so it repeats to the bit where the device's sums do.

        A server draws at the progress its task draws at (`TextGeneration.progress`), the run's end or a
        run's, and `reload` moves it to the version it serves.
        """
        mesh = task.mesh
        policy = task.controls()
        transforms, stopping, strategy = policy.components()
        groups = row_groups(mesh)
        # Its run's kernel pins, which every step it serves traces under (`Programs.context`).
        with within(spanned(mesh)), task.pinned():
            model, rows, room = served_rows(task, cache, strategy, chunk, slots, capacity, groups,
                                            apart=prefill_mesh is not None, repeatable=repeatable)
            return cls(
                model, task.placed, task.processor,
                # The caller's policy as the task holds it, its stop strings uncompiled and its criteria its
                # own, so a server's draws are read against what ends them
                # (`dew.inference.rollouts.check_ending`) and a caller reuses it whole; what it compiles to
                # is the server's `transforms` and `stopping`.
                sampling=dataclasses.replace(task.sampling, pad_token_id=policy.pad_token_id),
                transforms=transforms,
                stopping=stopping,
                grammar=strategy.grammar if isinstance(strategy, Sample) else None,
                rows=rows, slots=slots, capacity=room,
                admission=admission,
                default_budget=task.max_new_tokens,
                max_length=task.max_length,
                decode_steps=decode_steps, prefix=task.prefix, precision=task.precision,
                progress=task.progress, prefill_mesh=prefill_mesh, n=task.n, repeatable=repeatable,
            )

    @functools.cached_property
    def _held_tables(self) -> HeldRows:
        """The host tables the weights hold, padded past their own rows or not, which a reload hands at any
        placement's rows (`engine.checked`) and a prefill mesh copies at their own (row 19475): as the
        weights are placed, which a reload or a release keeps."""
        return held_tables(self.model, self.variables)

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

    @property
    def awaiting(self) -> bool:
        """Whether the last step found nothing to run while the store reads a waiting request's prefix, and
        another would find nothing more: none of what the store had to do has ended since, and no submission
        or withdrawal stirred the server. Each calls `arrived`; a read's end that a step has taken already,
        told late, changes nothing."""
        return bool(self._reads) and not self._goes_on()

    def _goes_on(self) -> bool:
        """Whether a step after one that found nothing may find something of this process's to run: something
        stirred the server since, or a request waits for nothing the store has still to do."""
        return self._stirred.is_set() or (not all(row.unread for row in self._reads) if self._reads
                                          else bool(self._waiting.queue))

    def wait_for_reads(self) -> None:
        """Return once a step may find something to run: at once, but where the server is `awaiting` a read.
        For a loop that steps this server alone; an engine turns to its other kinds. The processes of a
        server over several wait together, until one of them has something: each step is all of theirs."""
        if self.pooled:
            if self._halted:
                self._halted = False
                with within(self.programs.processes):
                    first_ready(self._goes_on, self._woken, phase="a prefix store's read or a request")
            return
        while self.awaiting:
            self._woken.clear()
            # Looked at again: what came before the clearing is seen here, what comes after ends the wait.
            if self.awaiting:
                self._woken.wait()

    def _stir(self) -> None:
        """Say that a step may find something to run."""
        self._stirred.set()
        self._wake()

    def _wake(self) -> None:
        """Have whoever waits for the server look whether it is `awaiting` still."""
        self._woken.set()
        self.arrived()

    def reload(self, variables: Variables, progress: Progress | None = None, *,
               borrowed: bool = False, then: Callable[[], None] | None = None) -> None:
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
        cache.

        An interrupt ends it as the snapshot is read and placed (`prepared`), the server left on the weights,
        the rows and the cache it had, or lands once the server serves the snapshot whole and `then`, where
        given, has said so (a rollout server names its version by it): the latter alone over several
        processes, on each of them (`together`), so none serves a snapshot another does not. A failure once
        the weights change, as the cache is opened or a repeatable server's rows are prepared, stops the
        server on every process (`fail`), which would serve neither snapshot whole."""
        changing = False

        def reloading() -> None:
            nonlocal changing
            serve = self.prepared(variables, progress, borrowed=borrowed)
            with interrupts_firm():
                changing = True
                serve()
                if then is not None:
                    then()

        with within(self.programs.processes):
            try:
                together("a server's reload", reloading)
            except Exception as failure:
                if changing:
                    self.fail(failure)
                raise

    def prepared(self, variables: Variables, progress: Progress | None = None, *,
                 borrowed: bool = False) -> Callable[[], None]:
        """What serves the snapshot `variables` (`reload`'s), once it is checked and placed beside the weights
        served, which nothing changes until then. Called, it changes the weights, their tables, the rows and
        the cache."""
        # Checked on the stored layers, a row at a time, and laid out as the server opened.
        sites, staged, served = self._scanned
        # A tree laid out as the served one already, leaf for leaf (a one-stage state's next snapshot), is
        # checked whole where it lies, its banks never cut and stacked again; any other layout is cut onto
        # its layers first.
        def paths(tree):
            return [path for path, _ in jax.tree_util.tree_leaves_with_path(tree)]

        given = paths(variables) if staged or self._weight_groups else ()
        packed_already = bool(self._weight_groups) and given == paths(self.variables)
        expected = self.variables if packed_already else self._source_shapes
        laid_out = packed_already or (staged and given == paths(expected))

        def laid() -> Variables:
            if progress is not None and (progress.updates is None) != (self.progress.updates is None):
                raise ValueError("a server serves the run's end or a run's progress, as it was built; build "
                                 "it from a task at a run's progress (LMObjective.policy) to serve a run's "
                                 "versions")
            with self.programs.context():
                if laid_out:
                    incoming = checked(variables, expected, self._held_tables)
                else:
                    # Each row where it lies, cut from a bank only as it is read (`StoredRow`).
                    incoming = checked(stored_layers(self.model, variables, lazily=True),
                                       self._layered_shapes, self._held_tables)
                    if staged:
                        incoming = checked(restaged(sites, incoming, served, stack=Stacked),
                                           self._source_shapes, self._held_tables)
            # A host table handed at another placement's padding holds zeros past its rows (row 19475).
            return zero_padded(incoming, expected, self._held_tables)

        with within(self.programs.processes):
            incoming = admitted(laid, pooled=self.pooled)
        # No copy of the weights is formed first: a run's rows are stacked (`Stacked`, row 19581) and a packed
        # group's members joined (`Members`, row 19308), each cast, in the one write that places the leaf, on
        # the served placement (`reloaded`, row 10822); a prefill mesh's copy is placed from it on its own.
        # Both lie before either is served, on every process, so a reload that fails leaves the server on the
        # weights, the rows and the cache it had (row 19428).
        packed = incoming if packed_already else pack_projections(incoming, self._weight_groups, Members)

        def placed() -> tuple[Variables, Variables, Variables | None]:
            held = reloaded(packed, self.variables, borrowed=borrowed, pooled=self.programs.pooled)
            # The tables of the weights, derived where they are placed: a reload that fails deriving them
            # leaves every process on the weights and tables it served.
            derived = self.programs.derived(held)
            return held, derived, None if self.programs.apart is None else self.programs.apart.copied(held)

        (served, derived, copied), _ = self.programs.agreed("reloaded weights", placed, lambda _: None)
        with self.programs.context():
            opening = self._store_opening(served, self.progress if progress is None else progress)

        return functools.partial(self._reloaded, served, derived, copied, opening, progress)

    def _reloaded(self, served: Variables, derived: Variables, copied: Variables | None,
                  opening: Opening | None, progress: Progress | None) -> None:
        """Serve `served`, placed (`prepared`), its tables `derived`, a prefill mesh's copy `copied` and its
        prefix store `opening`, at `progress` where given."""
        replay = self._seated_again()
        self.variables, self.programs.tables = served, derived
        if self.programs.apart is not None and copied is not None:
            self.programs.apart.variables = copied
        self.programs.bindings.clear()
        if progress is not None:
            self.programs.progress = progress
        self.rows.reloaded()
        if self.released:
            with self.programs.context():
                self._open(opening)
        else:
            self._use_store(opening)
        if self.sizes.repeatable:
            if self.pooled:
                # Prepare the same programs in every process without sharing tokens or request keys.
                def metadata() -> JSON:
                    return [[len(row.prompt), row.passes,
                             {name: group.tolist() for name, group in row.groups.items()}]
                            for row in replay]

                _, shapes = self.programs.agreed("serving replay", metadata, lambda local: local)
                replay = [Row(np.broadcast_to(np.int32(0), length), 0, 0, 0, Ticket(), passes=passes,
                              groups={name: np.asarray(group) for name, group in fields.items()})
                          for local in shapes for length, passes, fields in local]
            if replay:
                self._prepare_rows(replay)

    def _seated_again(self) -> list[Row]:
        """Return every running row to the queue's head, in its seating order, to prefill its prompt and its
        draws under the weights served now (`reload`): the draws of the call in flight read first, which the
        old weights made whole; the states their finished rows left for later prompts kept no more; and the
        slots stopped by the next step, on every process alike (`_seated`)."""
        self._settle()
        self._finished = []
        self._holding.clear()
        seating = sorted(self._rows.items(), key=lambda pair: pair[1].seat, reverse=True)
        for slot, row in seating:
            self._preempted(slot, row, self._unseated)
        return [row for _, row in seating if row.resumed]

    def submit(self, prompt: Prompt, max_new_tokens: int | None = None, *,
               key: int | jax.Array, adapter: str | None = None, loop_passes: int | None = None,
               session_id: str | None = None) -> Ticket:
        """Queue a single prompt from any thread. The ticket resolves to its `Generation` when all
        continuations finish. A zero token budget resolves immediately. Without an explicit budget
        the task's `max_new_tokens` or the remainder of its `max_length` applies.

        Use text, a token row or `ModelInputs` with standard positions and no media. Context and
        block groups travel with the row. Set `adapter` for an `AdapterSet`, or omit it for the base.
        Set `loop_passes` to run a looped model's block that many passes for the request, from one to the
        loop's count, or omit it for every pass: while a request of its rows gives one, the server steps
        the one program that runs each row at its own count (`Dense.counted`), and the program of every
        pass otherwise.

        `session_id` names what the request goes on, a conversation or an agent between its tools' calls, by
        any string the caller gives its every request. The pages its requests read and wrote, a finished
        one's whole history among them, are its own from then on: they give way after every page no live
        session owns, on the devices and in the host tier, so its next request finds them however long its
        tool ran, until `close_session`, or `PagedKV.session_ttl` with no request. The draws are the same
        without one. A server that keeps no prefix cache keeps nothing between requests, and refuses one."""
        if session_id is not None and not self.reuses_prefixes:
            raise ValueError("a session owns the prefix pages a server keeps between its requests, and this "
                             "server keeps none; serve with cache=PagedKV(prefix_cache=True)")
        # One row's key, folded the way `RowPlan.keys` folds row zero.
        return self._enqueued(prompt, max_new_tokens, row_seed(key, self.prng), 0, adapter, loop_passes,
                              session_id)

    def close_session(self, session_id: str) -> None:
        """End the session `session_id` (`submit`), from any thread: from the next step's seating on, the
        pages its requests alone read are the first to give way, on the devices, where they are reclaimed
        with no copy made, and in the host tier. A page some request outside it read too, a system prompt's,
        stays as any prefix's does. A request of it still running or waiting draws on as one of no session;
        one submitted after opens the session anew. A session the server knows nothing of is left so."""
        self._session(session_id, closes=True)

    def sleep_session(self, session_id: str) -> None:
        """Say that the session `session_id` (`submit`) sends its next request some while from now, from any
        thread: a tool runs long, or a user is away. The device pages its requests alone read are copied to
        the host tier behind the next steps and then the first to give way, their copies kept there as a live
        session's are, so the devices hold other requests' pages meanwhile and its next request reads them
        back. Over a cache of no host tier (`PagedKV.host_pages`) they give way with no copy."""
        self._session(session_id, closes=False)

    @interrupts_held()
    def _session(self, session: str, *, closes: bool) -> None:
        if isinstance(self.rows, PagedRows):
            self.rows.sessions.say(session, closes=closes)
            self._stir()

    @interrupts_held()
    def cancel(self, ticket: Ticket) -> None:
        """Withdraw `ticket`'s request, from any thread: one still waiting is dropped where it would seat
        (the ticket's own `cancel`), and one running is retired at the next step, each of its rows' slots
        drawing nothing more from that step and its pages back before any request seated after reads them
        (`_retired`), its ticket settled with `CancelledError` (row 17628: a rollout its scheduler cancelled
        kept its slot and its pages to its budget's end). A finished request is left as it is."""
        if ticket.done():
            return
        if ticket.cancel():
            # A step drops it from the queue, its prefix read or not.
            self._stir()
            return
        with self._withdrawal:
            self._withdrawing.setdefault(ticket, CancelledError("the request was withdrawn while it ran"))
        self._stir()

    def _enqueued(self, prompt: Prompt, max_new_tokens: int | None, seed: int | jax.Array,
                  fold: int, adapter: str | None = None, passes: int | None = None,
                  session: str | None = None) -> Ticket:
        """One ticket covers every continuation in draw order. Each continuation has its own pages. Every
        continuation queues under one admission (`Kind.admitting`): an engine closing takes all or none."""
        if self.released:
            raise ValueError("a released server admits a request once reload hands it weights")
        first = self._prepared(prompt, max_new_tokens, seed, fold, adapter, passes=passes)
        rows = [first, *(dataclasses.replace(self._prepared(prompt, max_new_tokens, seed, fold, adapter,
                                                            continuation, passes), ticket=first.ticket,
                                             continuation=continuation)
                         for continuation in range(1, self.n))]
        for row in rows:
            row.session = session
        # The queue alone changes under the fence; a row of no budget settles after it, its callbacks free to
        # submit or close.
        with interrupts_held():
            with self.admitting():
                for row in rows:
                    if row.budget:
                        self._waiting.append(row)
                    else:
                        self._waiting.check()
            self._stir()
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

    def _ends(self, row: Row, start: int, spans: Sequence[tuple[int, int]]) -> Callable[..., int]:
        """Where the seated `row`'s piece from its token `start` ends (`piece_end`), its prompt's groups lying
        over `spans` (`group_spans`), by the `cut` it is called for."""
        length = len(row.prompt)
        # Its slot holds its drafter's states before every piece but one straight after pages it shares.
        after_pages = row.ran < start == row.prefilled
        return functools.partial(piece_end, length, start, chunk=self.rows.chunk, spans=spans,
                                 kept=row.snapshots,
                                 least=self.rows.least(after_pages) if self._splits else length)

    def _next_piece(self, row: Row) -> NextPiece:
        """The seated `row`'s next prompt piece, ending where `piece_end` says: at most the server's `chunk`
        and what this step was sized to (`Row.cut`), with the end of the shortest it could be."""
        ends = self._ends(row, row.prefilled, group_spans(row.groups))
        return NextPiece(row.prefilled, ends(cut=row.cut), ends(cut=1), row.cut or self.rows.chunk or 0,
                         len(row.prompt), tuple(sorted(row.groups)), row.seat)

    def step(self) -> None:
        """Advance the running rows, seat new ones and resolve finished requests. One thread owns
        stepping. The previous call's device results can overlap the current call. It waits for no read of
        the prefix store: where nothing else is left to do it returns, `awaiting` one.

        On the main thread an interrupt lands as it returns, or in what it compiles where one process steps
        the server, which fails it: what a step takes, a withdrawn request, a row's slot, a finished one's
        draws, it settles before it ends."""
        with interrupts_firm() if self.pooled else interrupts_held():
            self._stepped()

    def _stepped(self) -> None:
        """One step (`step`), interrupts held."""
        self._stirred.clear()
        self._reads, self._halted = (), False
        if self.sizes.repeatable and not self._batched and not any(self.programs.agreed(
                "serving batch", lambda: bool(self._rows or self._pending is not None), bool)[1]):
            self._anew()
        waiting_step: Lacking | None = None
        while True:
            timed = self.programs.padding.last
            (pending, _), said = self.programs.agreed("serving step", self._seated, lambda held: held[1])
            retired = sorted({slot for held in said for slot in held["retired"]})
            if retired:
                self._stopped(retired)
            self._moved_down([tuple(pair) for held in said for pair in held["moves"]])
            if not self.sizes.repeatable:
                steps = held_by_all(held["decodes"] for held in said)
                self.programs.narrowest = min((step.rows for step in steps), default=self.sizes.group)
            if not any(held["busy"] for held in said):
                # Nothing to run anywhere: the host reads the last call's draws, and the slots of rows
                # withdrawn are free for the next seating (row 17650: held until a step that ran, an empty
                # call a request seated after paid first).
                self._settle()
                self._retiring.clear()
                return
            if any(held["running"] for held in said):
                if all(held["ending"] or not held["running"] for held in said):
                    # The call in flight ends every row at its budget: another would draw for none of them.
                    # Read it, and seat the requests that wait in the slots it leaves.
                    self._settle()
                    self._retiring.clear()
                    continue
                size, admitting, lacking = self._sized(said)
                waiting_step = waiting_step or lacking
                if size is not None:
                    break
                # A row's piece was cut to what a step takes now, or fits none: seat again.
                continue
            holding = any(held["holding"] for held in said)
            if not (holding or any(held["retiring"] for held in said)):
                # Work is left that no seating took (a request queued after the seating read the queue, or one
                # whose prefix the store is reading) and no slot a step frees: a later step seats it, no call
                # driving no row (row 17725's review), once something stirs the server (`awaiting`). A read of
                # the draws that fails on one process stops them all, none left to wait for it.
                self.programs.agreed("serving halt", lambda: (self._settle(),), lambda _: None)
                self._reads, self._halted = self.rows.unended, True
                return
            # Requests wait, and no row runs anywhere, the slots they would take held only until the last
            # call's draws there are read or a finished row's state is kept: read them, keep those states,
            # free the slots and seat again, never an empty call first (row 17684: a one-slot server's
            # replacement queued as its occupant was withdrawn waited through a whole call that drove no row;
            # row 17726: a continuation queued behind a finished row's capture hold alike).
            self._settle()
            self._retiring.clear()
            if holding:
                finished = self.programs.agreed("serving captures", self._finished_said, lambda held: held)[1]
                with self.programs.context():
                    self._kept_states([(slot, entry) for held in finished for slot, entry in held])
        restores = [tuple(pair) for held in said for pair in held["restores"]]

        def admitted() -> tuple[tuple[Admission | None, list[np.ndarray], list[list[Shared]]], dict]:
            recalled = self._recalled()
            admission = self._admit(pending, admitting, size)
            if isinstance(self.rows, PagedRows):
                # A history whose entry a prompt's state took this seating keeps nothing (`States.withdrawn`).
                withdrawn = self.rows.withdrawn()
                self._finished = [(slot, entry) for slot, entry in self._finished if entry not in withdrawn]
            # The drawing rows' pages their tables lack, which the call reads (`_grown`).
            tables, grew = self._tables()
            return (admission, tables, recalled), {
                "captures": [list(pair) for pair in self._captures],
                "finished": [list(pair) for pair in self._finished],
                "tables": grew, "recalled": max(map(len, recalled)), **self._owed()}

        # The admission is built on every process, and a failure building it stops every one, as the
        # seating's does; each process's captures and page copies come back with it.
        ((admission, tables, recalled), _), booked = self.programs.agreed(
            "serving admission", admitted, lambda held: held[1])
        captures = [tuple(pair) for held in booked for pair in held["captures"]]
        finished = [tuple(pair) for held in booked for pair in held["finished"]]
        with self.programs.context():
            # A finished row's state first, before a spill reads its entry or a restore seats it.
            self._kept_states(finished)
            # Reclaimed pages are read before anything writes them.
            self._copied("page", booked)
            # A state giving way goes to the host, and one a seated row reads comes back, before restores.
            self._copied("state", booked)
            for slots, entries in self._by_group(restores, self.slots // self.groups, 0):
                self._resident, self._carried = self.programs.movers["restored"](
                    self._resident, self._carried, self._states, slots, entries)
            self._restores = []
            self._told(booked, tables, recalled)
            call = self.programs.next_call(said, size, admission, self._resident, self._carried)
            for row in self._rows.values():
                row.held = row.due
            # Each row's place in the call's draws, which hold the rows of each group it runs.
            count = call.placement.rows or self.sizes.group
            ran = [(slot // self.sizes.group * count + slot % self.sizes.group, row, row.seat)
                   for slot, row in self._rows.items()]
            launched = time.perf_counter()
            error, (self._resident, self._carried, told) = self.programs.run(
                call, self._handed, self._resident, self._carried)
            # On its way home as it is made, so the step that reads it waits for no copy.
            told.words.copy_to_host_async()
            made = _InFlight(error, told, ran, self.programs.step_of(call), launched, self.steps,
                             self._sure(pending, call.size))
            self._capture(captures)
            self._captures = []
        if timed is not None:
            self.programs.padding.timed(timed[0], max(held["took"] for held in said))
        self.programs.call_ahead(said, call, waiting_step)
        self.steps += self.sizes.iterations(call.size)
        self._settle(landing=False)
        # The call just made draws nothing at a withdrawn row's slot (`_stopped`), and the one before it has
        # been read: the slot is free for the next seating.
        self._retiring.clear()
        self._pending = made

    def _sure(self, pending: Sequence[Sequence[tuple[int, Row]]], size: AdmittedSize | None
              ) -> dict[int, int]:
        """The draws each row takes at least in the call of `size` its step just made (`_InFlight.sure`): one
        an iteration for each whose prompt has ended, but for a row whose last piece, among the step's
        `pending`, ran in the forward the others' blocks are verified in, which draws from the next call
        on."""
        placement = self.rows.placement
        later = {row.seat for waiting in pending for _, row in waiting} if (
            placement.plan is not None and placement.mixed) else set()
        return {row.seat: self.sizes.iterations(size) for row in self._rows.values()
                if row.prefilled == len(row.prompt) and row.seat not in later}

    def _finished_said(self) -> JSON:
        """This process's finished rows whose states a capture keeps (`_kept_history`), `(slot, entry)`
        each, as every process agrees on them (`Programs.agreed`)."""
        return [[slot, entry] for slot, entry in self._finished]

    def _kept_states(self, finished: list[tuple[int, int]]) -> None:
        """Keep each finished row's state at the entry its history names (`finished`, every process's `(slot,
        entry)`, `_kept_history`), and free the slots their capture held (`_holding`)."""
        self._capture(finished)
        self._finished = []
        self._holding.clear()

    def _capture(self, pairs: Sequence[tuple[int, int]]) -> None:
        """Keep the state of each of `pairs`' slots at its entry, every process's, an admission's width of a
        group's a call of the capture's one program."""
        for slots, entries in self._by_group(pairs, self.admission // self.groups, 1):
            self._states = self.programs.movers["captured"](
                self._states, self._resident, self._carried, slots, entries)

    def _told(self, booked: Sequence[Mapping], tables: Sequence[np.ndarray],
              recalled: Sequence[Sequence[Shared]]) -> None:
        """Write what the next call reads of its rows beside its admission, each where some process has any
        (`booked`): the pages its drawing rows took (`_tables`), and the tokens its rows share (`_recalled`),
        as many lanes of them a call as there are slots."""
        def written(mover: str, local: Sequence[np.ndarray]) -> None:
            self._resident, self._carried = self.programs.movers[mover](
                self._resident, self._carried, *self.programs.placed(local))

        if any(held["tables"] for held in booked):
            written("written_tables", tables)
        size = self.slots // self.groups
        for first in range(0, max(held["recalled"] for held in booked), size):
            assert self.sizes.lane is not None, "a row's pieces write its history where they lie in lanes"
            held = {name: np.full((size * len(self._local), *field.shape), field.fill, field.dtype)
                    for name, field in shared_fields(self.sizes.lane, slots=size).items()}
            for position, lanes in enumerate(recalled):
                for index, lane in enumerate(lanes[first:first + size], position * size):
                    held["slots"][index], held["places"][index] = lane.slot, lane.place
                    at = index, slice(len(lane.tokens))
                    held["tokens"][at], held["real"][at] = lane.tokens, True
            written("remembered", list(held.values()))

    def _by_group(self, pairs: Sequence[tuple[int, int]], count: int, dropped: int
                  ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """`pairs`, (slot, entry) each, as the programs that move row states take them (`by_group`)."""
        if not pairs:
            return iter(())
        assert isinstance(self.rows, PagedRows), "a state moves where rows keep one"
        return by_group(pairs, self.groups, self.slots // self.groups, self.rows.states, count, dropped)

    def _stopped(self, slots: list[int]) -> None:
        """The device's `slots`, every process's retired rows' (`_retired`), drawing nothing more from the
        next call on (`Programs.stopped`): a call after writes none of the pages their rows gave back, which
        a request seated after them reads."""
        with self.programs.context():
            self._carried = self.programs.stopped(self._carried, slots)

    def _owed(self) -> dict[Kind, list[list[list[int]]]]:
        """The copies this process's seating owes of its pool's pages and of its row states' entries, as every
        process's calls take them (`serving_moves.Places.owed`)."""
        if not isinstance(self.rows, PagedRows):
            return {}
        parts = {group: self.rows.pages[group] for group in self._local}
        owed: dict[Kind, Mapping[int, Transfers]] = {
            "page": {group: part.drained() for group, part in parts.items()},
            "state": {group: part.states.drained() for group, part in parts.items()
                      if part.states is not None}}
        return {kind: places.owed(owed[kind]) for kind, places in self._places.items()}

    def _copied(self, kind: Kind, booked: Sequence[Mapping[str, list[list[list[int]]]]]) -> None:
        """Make the copies every process `booked` (`_owed`): the pool's pages' before the step's program
        writes any page, its row states' entries' before the step's restores."""
        out, back = ([(group, place) for held in booked if kind in held for group, place in held[kind][side]]
                     for side in (0, 1))
        if not out and not back:
            return
        reading, writing = (("read_pages", "written_pages") if kind == "page"
                            else ("read_entries", "written_entries"))

        def read(places: np.ndarray) -> Variables:
            held = (self._resident, self._carried) if kind == "page" else (self._states,)
            return self.programs.movers[reading](*held, places)

        def write(places: np.ndarray, held: Variables) -> None:
            if kind == "page":
                self._resident, self._carried = self.programs.movers[writing](
                    self._resident, self._carried, places, held)
            else:
                self._states = self.programs.movers[writing](self._states, places, held)

        self._places[kind].move(out, back, read=read, home=pinned, write=write, placed=self.programs.placed)

    def run(self) -> None:
        """Step until every queued and running request has resolved. A step that fails stops the server:
        every request it holds settles with the failure (`fail`), which `run` raises. The server's processes
        run it as one operation (`together`): an interrupt one takes lands between two steps, in what they
        agree there, or as they end the run, so each of them stops at one step or returns."""
        with interrupts_held_but() as let, within(self.programs.processes):
            def served() -> None:
                while any(self.programs.agreed("serving round", lambda: let(self._busy), bool)[1]):
                    self.step()
                    self.wait_for_reads()
                self._settle()

            try:
                together("serving run", served)
            except BaseException as failure:
                self.fail(failure)
                raise

    def _busy(self) -> bool:
        """Whether a request of this process's waits for a slot or holds one, refused once the server
        failed."""
        self._waiting.check()
        return bool(self._waiting.queue or self._rows)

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
        on before the step (`Programs.agreed`): whether this process has work, each of its groups' pieces
        (`_next_piece`) and the states it restores; the slots of the rows it retired (`_retired`), which
        every process stops before the step (`step`); and whether a row runs here, and whether a slot here
        waits only for the call in flight to be read (`_retiring`), which `step` reads and seats again; and
        whether every row here is `ending`, its budget spent by the draws it is sure to take in that call.

        Before it seats, each drawing row takes the pages its next call's draws reach (`_grown`), the rows
        seated last preempted where the pool lacks them. `reach` is the most slots one of its rows holds once
        the call runs, which a decoding step reads to (`Dense.reach`)."""
        retired, self._unseated = [*self._unseated, *self._retired()], []
        self._waiting.check()
        if isinstance(self.rows, PagedRows):
            self.rows.sessions.settled([*self._rows.values(), *list(self._waiting.queue)])
        self._grown(retired)
        size, share = self.slots // self.groups, self.admission // self.groups
        # Another process's groups hold no slot this one seats; none is looked for while no request waits.
        waiting = bool(self._waiting.queue)
        free = [[slot for slot in range(group * size, (group + 1) * size)
                 if slot not in self._rows and slot not in self._holding and slot not in self._retiring]
                if waiting and group in self._local else [] for group in range(self.groups)]
        # Each group's prompt pieces left this step: its share, less its rows still prefilling, which take
        # theirs first (`pending` below).
        room = [share] * self.groups
        for slot, _ in self._prefilling():
            room[slot // size] -= 1
        self.rows.fetch_ahead(self._waiting.queue, self.slots)
        seated = self.rows.seat(self._waiting.queue, free, room, self._claimed)
        self.rows.prefetch(self._waiting.queue, self.slots)
        # After seating: a request another thread submitted while the queue
        # was read is seated too, and is admitted after it was submitted.
        now = time.perf_counter()
        for slot, row in seated:
            if row.ticket.admitted is None:
                row.ticket.admitted = now
            self._seats += 1
            row.seat, row.slot = self._seats, slot
            self._rows[slot] = row
            if row.restore is not None:
                self._restores.append((slot, row.restore))
        occupied = {0: len(self._rows)} if self.groups == 1 else Counter(slot // size for slot in self._rows)
        fullest = max(occupied.values(), default=0)
        moves = self._compacted(fullest)
        pending: list[list[tuple[int, Row]]] = [[] for _ in range(self.groups)]
        # Each group's next pieces, oldest first, and the slots they and the drawing rows reach.
        pieces: dict[int, list[NextPiece]] = {}
        reach = max((row.due for row in self._rows.values()), default=0)
        prefilling = self._prefilling()
        # The seat still to write each page a row beside it awaits, whose piece runs in that one's step at the
        # soonest.
        awaited = {(row.group, page) for _, row in prefilling for page in row.awaits}
        writers = {page: row.seat for _, row in prefilling
                   for page in awaited & self.rows.unwritten(row)} if awaited else {}
        for slot, row in prefilling:
            group, piece = slot // size, self._next_piece(row)
            reach = max(reach, self._due(row, piece.end))
            if len(pending[group]) < share:
                pending[group].append((slot, row))
                pieces.setdefault(group, []).append(piece._replace(after=sorted(
                    {writers[row.group, page] for page in row.awaits if (row.group, page) in writers})))
        # Whether a seated row runs a count of a looped model's passes of its own (`Row.passes`).
        counted = any(row.passes is not None for row in self._rows.values())
        # Whether work is left once the seating dropped each request cancelled as it waited (row 17725: read
        # before it, a cancelled request's place in the queue launched a call that drove no row).
        busy = self._busy()
        # The rows the call in flight ends at their budgets, which draw nothing in the next.
        sure = {} if self._pending is None else self._pending.sure
        ending = sum(len(row.tokens) + sure.get(row.seat, 0) >= row.budget for row in self._rows.values())
        # A repeatable step always takes its exact shape. Its processes exchange no program lists.
        stands = not self.sizes.repeatable
        return pending, {"busy": busy, "pieces": list(pieces.items()),
                         "restores": [list(pair) for pair in self._restores], "counted": counted,
                         "retired": retired, "running": len(self._rows),
                         "ending": 0 < len(self._rows) == ending,
                         "retiring": bool(self._retiring),
                         "holding": bool(self._holding), "deepest": self._deepest(),
                         "drawing": len(self._rows) - len(prefilling) - ending,
                         "served": list(self._served),
                         "decodes": list(self.programs.over.decodes) if stands else [],
                         "admits": ({repr(size): list(compiled)
                                     for size, compiled in list(self.programs.over.admits.items())}
                                    if stands and (self.pooled or pieces) else {}),
                         # Before what is refused: with none behind, that holds what the last one was.
                         "calls_behind": self.programs.compiles_behind, "refuses": self.programs.refuses(),
                         "took": 0.0 if (last := self.programs.padding.last) is None else last[1],
                         "moves": moves, "rows": self._highest(), "packed": fullest,
                         "occupied": list(occupied.items()) if pieces else [],
                         "reach": reach}

    def _prefilling(self) -> list[tuple[int, Row]]:
        """Each seated row whose prompt has pieces left, with its slot."""
        return [(slot, row) for slot, row in self._rows.items() if row.prefilled < len(row.prompt)]

    def _highest(self) -> int:
        """How many slots of its group the highest of this process's rows takes, which a step runs
        (`StepSizes.run`)."""
        return max((slot % self.sizes.group + 1 for slot in self._rows), default=0)

    def _compacted(self, fullest: int) -> list[list[int]]:
        """Move rows down to their groups' lowest free slots where the steps then run fewer (`StepSizes.run`),
        and say which, `[from, to]` each, for every process to move on its devices (`serving_kernel._moved`),
        once a step that runs fewer than they take is compiled (`Programs.narrowest`), and the move with it.
        New rows take the lowest slots, so rows sit high only as those below them end, and moving them once
        their count halves moves no more rows than ended since. A slot a call in flight or a capture still
        reads (`_retiring`, `_holding`) takes none."""
        size = self.sizes.group
        fits = self.sizes.run(fullest)
        if max(fits, self.programs.narrowest) >= self.sizes.run(self._highest()):
            return []
        taken = {*self._rows, *self._retiring, *self._holding}
        moved: dict[int, int] = {}
        for group in {slot // size for slot in self._rows}:
            free = [slot for slot in range(group * size, group * size + fits) if slot not in taken]
            above = [slot for slot in self._rows if slot // size == group and slot % size >= fits]
            moved.update(zip(above, free, strict=False))
        # In the order they were, which says which row's piece goes first.
        self._rows = {moved.get(slot, slot): row for slot, row in self._rows.items()}
        for slot, row in self._rows.items():
            row.slot = slot
        self._restores = [(moved.get(slot, slot), entry) for slot, entry in self._restores]
        return [list(pair) for pair in moved.items()]

    def _moved_down(self, moves: Sequence[tuple[int, int]]) -> None:
        """Move the rows every process said on the devices, `(from, to)` each (`_compacted`)."""
        if not moves:
            return
        group = self.sizes.group
        with self.programs.context():
            for sources, targets in by_group(moves, self.groups, group, group, group // 2, 1):
                self._resident, self._carried = self.programs.moved(
                    self._resident, self._carried, sources, targets)

    def _due(self, row: Row, end: int) -> int:
        """The slots `row` holds once a call prefills its prompt to `end`: the piece's, and where it ends the
        prompt what the call writes past it (`admitted_writes`)."""
        fed = admitted_writes(self.rows.placement)
        return end if end < len(row.prompt) else min(row.most, end + fed)

    def _sized(self, said: Sequence[Mapping]
               ) -> tuple[AdmittedSize | None, Mapping[int, Sequence[int]], Lacking | None]:
        """The size of this step's admission of the pieces every process said wait (`_seated`), and the groups
        whose rows it takes, each with its waiting rows' seats in the order the step takes them: as many of
        each group's as the devices have room for the step's workspace beside what lies there
        (`Programs.fitting`) and as lose them and the rows that draw least (`Padding`), each cut to a width
        where that does (`_least_lost`), the oldest first, the rest a later step's, and where prompts prefill
        in a forward of their own those of one width before any narrower (`_bucketed`); where one a group is
        already too many, the group's alone whose row was seated first. Where that one row's own
        piece passes the room, it is cut to what fits, for this step alone (`Row.cut`), or where there is none
        shorter its request fails (`_cut`), and no size: the rows are to be seated again, as where a piece is
        cut to a width. The next step reads its own room from the server's `chunk` on. No step known to pass
        its devices' room is launched, and no row pays for another's piece.

        No request waits on a compile either, but in a repeatable server, where a compiled step can prefill
        its piece: that step takes it, padded, or cut to it as for the room, and the size given last is the
        step to compile behind the others (`Programs.fitting`, None for none). Where there is no such step a
        prompt waits in its slot beside rows that draw, no size taking it, and its step compiles here where
        none does."""
        waiting = {group: [NextPiece(*piece) for piece in rows] for held in said
                   for group, rows in held["pieces"]}
        counted, drawing = any(held["counted"] for held in said), sum(held["drawing"] for held in said)
        settled = self.steps if self._pending is None else self._pending.start
        self.programs.padding.completed(
            settled, self.sizes.group, (each for held in said for each in held["served"]),
            {group: count for held in said for group, count in held["occupied"] if group in waiting})
        self._served.clear()
        alike, queued = {group: len(rows) for group, rows in waiting.items()}, 0
        if waiting and self.sizes.two_forwards:
            queued = sum(alike.values())
            waiting, alike = self._bucketed(waiting)
            queued -= sum(alike.values())

        def taken(groups: Iterable[int], rows: int | None = None) -> list[NextPiece]:
            """The first `rows` pieces that wait in each of `groups`, each as much of its prompt as the step
            reads of any (`cut`), or the shortest it can be."""
            return [piece._replace(end=min(piece.end, max(piece.least, piece.start + cut)))
                    for group in groups for piece in waiting[group][:rows]]

        laned = False

        def sized(rows: int, groups: tuple[int, ...]) -> AdmittedSize:
            if laned:
                return self.sizes.laned(rows * bool(groups), counted=counted)
            pieces = taken(groups, rows)
            return AdmittedSize(
                rows, self.sizes.piece([(piece.start, piece.end, piece.most) for piece in pieces]),
                tuple(sorted({name for piece in pieces for name in piece.fields})), counted,
                self.sizes.alone(drawing=drawing > 0, final=any(piece.final for piece in pieces)))

        def order(groups: Iterable[int]) -> dict[int, list[int]]:
            return {group: [piece.seat for piece in waiting[group]] for group in groups}

        groups: tuple[int, ...] = tuple(sorted(waiting))
        if not groups:
            return sized(0, groups), {}, None
        self.programs.asked_again(said)
        every, stands = [piece for rows in waiting.values() for piece in rows], not self.sizes.repeatable
        cut = max(piece.end - piece.start for piece in every)
        width = sized(self.sizes.share, groups).piece.width
        lane = self.sizes.lane

        def padded():
            return self._least_lost(
                [[piece.length - piece.start for piece in rows[:alike[group]]]
                 for group, rows in waiting.items() if alike[group]],
                width, drawing=drawing, counted=counted, cuts=self._cuts, queued=queued)

        if lane is not None and not any(
                piece.fields or (piece.most and piece.most < lane) for piece in every):
            laned, counts, cut, lost = self._arranged(
                [[piece.end - piece.start for piece in rows] for rows in waiting.values()],
                width, drawing=drawing, counted=counted)
        else:
            counts, cut, lost = padded()

        def fitted(rows: Sequence[int], groups: tuple[int, ...]
                   ) -> tuple[AdmittedSize | None, Mapping[AdmittedSize, Sequence[Fit]], Lacking | None]:
            size, known, behind = self.programs.fitting(
                [sized(count, groups) for count in rows], said, beside=drawing > 0 and stands, waiting=(
                    self.sizes.waiting(taken(groups), lost, laned=laned) if stands else None))
            if behind is None or size is None or lost is None:
                return size, known, None if behind is None else Lacking(behind)
            sooner = lost(behind.rows, behind.piece.width) / lost(size.rows, size.piece.width)
            return size, known, Lacking(behind, 1 - sooner)

        size, known, lacking = fitted(counts, groups)
        if size is None and lacking is None and laned:
            # A single lane may exceed the available workspace. A row can be cut below
            # a lane, down to the shortest piece the model can prefill.
            laned = False
            counts, cut, lost = padded()
            size, known, lacking = fitted(counts, groups)
        first = min(groups, key=lambda group: (waiting[group][0].seat, group))
        if size is None and lacking is None and len(groups) > 1:
            groups = (first,)
            size, known, lacking = fitted((1,), groups)
        if size is None and lacking is not None:
            return sized(0, ()), {}, lacking
        if size is None:
            piece = waiting[first][0]
            self._cut(first, piece, shorter(sized(1, groups), piece.least - piece.start, known))
            return None, {}, None
        if size.laned:
            return size, order(groups), lacking
        longer = [(group, piece) for group in groups for piece in waiting[group][:size.rows]
                  if piece.end - piece.start > size.piece.width]
        for group, piece in longer:
            self._cut(group, piece, size.piece.width)
        return None if longer else size, order(groups), lacking

    def _bucketed(self, waiting: Mapping[int, Sequence[NextPiece]]
                  ) -> tuple[dict[int, list[NextPiece]], dict[int, int]]:
        """The pieces of `waiting` a step of the prompts' own forward may take, by group, and how many of each
        group's are padded to the step's width: that of the piece seated first of all, which no step passes
        over, and of its fields. Those of that width come first, the oldest before the rest, and after them
        the narrower, which a step takes in the rows its bucket leaves over. A wider one waits for a step of
        its own width, as beside it each of these would be padded to it, and with it each that reads a page
        it is to write (`NextPiece.after`): however few of these a step takes, a page's writer is before its
        reader."""
        def width(piece: NextPiece) -> int:
            return self.sizes.piece([(piece.start, piece.end, piece.most)]).width

        first = min(waiting, key=lambda group: (waiting[group][0].seat, group))
        oldest = waiting[first][0]
        step = width(oldest)
        taken: dict[int, list[NextPiece]] = {}
        alike: dict[int, int] = {}
        for group, rows in waiting.items():
            fits = [piece for piece in rows if piece.fields == oldest.fields and width(piece) <= step]
            held: list[NextPiece] = []
            # Oldest first within each, as `sorted` keeps what it finds equal in order.
            for piece in sorted(fits, key=lambda piece: width(piece) < step):
                if {*piece.after} <= {before.seat for before in held}:
                    held.append(piece)
            if held:
                taken[group] = held
                alike[group] = sum(width(piece) == step for piece in held)
        return taken, alike

    def _cut(self, group: int, piece: NextPiece, most: int | None) -> None:
        """Cut `piece`, the next of a row of `group`'s, to `most` tokens for this step (`Row.cut`,
        `cut_piece`), where its slot is this process's. It writes the rest of its pages in later steps then,
        so a row that named one of those returns to the queue. None, no shorter piece computes its tokens and
        no device has room for this one: its request fails, which the next seating retires (`_retired`), and
        the rest run."""
        row = next((row for row in self._rows.values() if row.seat == piece.seat), None)
        if group not in self._local or row is None:
            # Another process's, or one an earlier cut returned to the queue.
            return
        if most is None:
            with self._withdrawal:
                self._withdrawing.setdefault(row.ticket, MemoryError(
                    f"prefilling {piece.end - piece.start} of the request's tokens in one piece takes more "
                    "workspace than the server's devices have room for beside its weights and cache, and no "
                    "shorter piece computes them"))
            return
        row.cut = cut_piece(self._ends(row, row.prefilled, group_spans(row.groups)), piece.start, piece.end,
                            most)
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

    def _pieces_of(self, pending: Sequence[tuple[int, Row]], size: AdmittedSize
                   ) -> Iterator[tuple[int, Row, int]]:
        """A group's `pending` rows' next pieces in the order its step takes them, each its row's, and the
        token it ends before: one a row, or where a step lays them in lanes each lane of the row's
        (`StepSizes.lane`), before the next row's."""
        for slot, row in pending:
            start, end = row.prefilled, self._next_piece(row).end
            stops = range(start, end, size.piece.width)[1:] if size.laned else ()
            yield from ((slot, row, stop) for stop in (*stops, end))

    @functools.cached_property
    def _splits(self) -> bool:
        """Whether a prompt prefills in pieces here: its model computes it so, and the rows a piece goes on
        from are read by the step or on the mesh that prefills it."""
        read = isinstance(self.rows, PagedRows) or self.sizes.apart or self.mixed_refusal is None
        return read and unserved_modes(self.model, chunked=True) is None

    def _grown(self, retired: list[int]) -> None:
        """Each drawing row's slots once the next call runs (`Row.due`: the slots its call writes,
        `written`, to its most), oldest seated first, and over a paged cache the pages they reach
        (`PagedRows.grow`). Where its group's part lacks them, the row the group seated last is preempted
        (`_preempted`), as vLLM's scheduler preempts its newest request, itself where none was seated after
        it: a pool never holds less than a lone row's most (`PagedRows.refuse`)."""
        rows, written = self.rows, self.sizes.written
        size = rows.pages[0].size if isinstance(rows, PagedRows) else None
        reaching = []
        for slot, row in self._rows.items():
            if row.prefilled < len(row.prompt):
                continue
            row.due = min(row.most, row.held + written)
            # A row crosses into a new page once in a page's steps: no other asks the pool for one.
            if size is not None and row.due > len(row.pages) * size:
                reaching.append((slot, row))
        if not isinstance(rows, PagedRows):
            return
        for slot, row in sorted(reaching, key=lambda pair: pair[1].seat):
            if slot not in self._rows:
                continue
            while not rows.grow(row):
                last = max(((other, held) for other, held in self._rows.items() if held.group == row.group),
                           key=lambda pair: pair[1].seat)
                self._preempted(*last, retired)
                self.preempted += 1
                if last[0] == slot:
                    break

    def _tables(self) -> tuple[list[np.ndarray], bool]:
        """The pages a drawing row took since the device's table last held its pages (`Row.synced`), each at
        its column, as `(slots, columns, pages)` of this process's groups in order, each group's padded to the
        most its rows take a call (`written` slots' pages a row), a slot at the group's size dropped
        (`table_program`); and whether a row took any. An admitted row's admission writes its table whole."""
        if not isinstance(self.rows, PagedRows):
            return [], False
        size = self.slots // self.groups
        count = size * self.rows.needed(self.sizes.written)
        updates = np.zeros((3, len(self._local), count), np.int32)
        updates[0] = size
        filled = [0] * len(self._local)
        for slot, row in [pair for pair in self._rows.items() if pair[1].synced != len(pair[1].pages)]:
            if row.prefilled < len(row.prompt):
                continue
            position = self._local.index(slot // size)
            at = slice(filled[position], filled[position] + len(row.pages) - row.synced)
            updates[0, position, at] = slot % size
            updates[1, position, at] = np.arange(row.synced, len(row.pages))
            updates[2, position, at] = row.pages[row.synced:]
            filled[position] = at.stop
            row.synced = len(row.pages)
        return list(updates.reshape(3, -1)), any(filled)

    def _recalled(self) -> list[list[Shared]]:
        """The tokens this process's rows share with prompts before theirs, by its groups in order, in lanes.
        No piece of a row's holds them, and where a step lays its prompts in lanes each piece writes its own
        alone in the row's history (`Admission.places`), so another program writes these (`history_program`),
        once a seating, before the row's first piece; and with them a preempted row's last draw where its next
        block feeds that (`Row.unfed`), which no piece prefills. None where the policy reads no row's tokens
        (`Programs.recalls`): a burst over one long system prompt took a call for every lane a slot of it."""
        found: list[list[Shared]] = [[] for _ in self._local]
        if (lane := self.sizes.lane) is None or not self.programs.recalls:
            return found
        size = self.slots // self.groups
        for slot, row in [pair for pair in self._rows.items() if not pair[1].told]:
            owed = [(start, row.prompt[start:min(start + lane, row.prefilled)])
                    for start in range(0, row.prefilled, lane)]
            if row.unfed >= 0:
                owed.append((len(row.prompt), np.asarray([row.unfed], row.prompt.dtype)))
            for start, tokens in owed:
                found[self._local.index(slot // size)].append(
                    Shared(slot % size, self._place(row, start), tokens))
                row.told = True
        return found

    def _place(self, row: Row, token: int) -> int:
        """Where `token` of `row`'s prompt lies in its history (`Slots`): the request's own end at `capacity`,
        and a preempted row's draws, the last `resumed`, go on from there."""
        return self.capacity - (len(row.prompt) - row.resumed) + token

    def _deepest(self) -> int:
        """The most a row may feed in the next call's first block. A drawing row may deepen by one a
        block of the call in flight (`draft_depth`), a row still prefilling by none. `StepSizes.needed`
        counts any further blocks of the next call once its admission is known."""
        block, opening = self.sizes.whole.tokens, self.sizes.opening
        if opening is None or block == 1:
            return block
        unread = 0 if self._pending is None else self._pending.told.iterations
        depths = (int((opening if row.acceptance is None else row.acceptance)[2])
                  + (unread if row.prefilled == len(row.prompt) else 0) for row in self._rows.values())
        return min(block, max(depths, default=1))

    def _preempted(self, slot: int, row: Row, retired: list[int]) -> None:
        """Preempt `row` from `slot`, so a row seated before it takes its pages, or it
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
        row.restore, row.ran, row.snapshots, row.cut, row.prefetched = None, 0, (), None, False
        row.awaits = ()
        row.told = False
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

    def _admit(self, pending: Sequence[Sequence[tuple[int, Row]]], order: Mapping[int, Sequence[int]],
               admitted: AdmittedSize) -> Admission | None:
        """This step's admission of the `pending` pieces (`_seated`), each group's rows by their seats in the
        `order` and at the size every process agreed on (`_sized`), None for no rows: padded to the fewest
        rows that hold every group's pieces, not to the whole admission, so a request arriving alone prefills
        one row. The admission's rows come group by group, as the slots do, and each names its slot within its
        group."""
        if not (share := admitted.rows):
            return None
        size, width, capacity = self.slots // self.groups, admitted.piece.width, self.capacity
        # This process's rows of the admission, its groups' in order (`local_groups`).
        seated = {row.seat: (slot, row) for waiting in pending for slot, row in waiting}
        chosen = [(position * share + index, *piece) for position, group in enumerate(self._local)
                  for index, piece in enumerate(itertools.islice(self._pieces_of(
                      [seated[seat] for seat in order.get(group, ())], admitted), share))]
        for _, _, row, end in chosen:
            row.due = self._due(row, end)
        for _, _, row, _ in chosen:
            row.cut = None
        count = share * len(self._local)
        held = {name: np.full((count, *field.shape), field.fill, field.dtype)
                for name, field in self.programs.carries(admitted).items()}
        del held["keys"]
        keys: dict[int, jax.Array] = {}
        seeds = np.zeros((count,), np.int64)
        seeded = np.zeros((count,), bool)
        folds = np.zeros((count,), np.int32)
        continuations = np.zeros((count,), np.int32)
        for index, slot, row, end in chosen:
            piece = row.prompt[row.prefilled:end]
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
            row.read += -(-len(piece) // LEAST_PIECE) * LEAST_PIECE
            self._book_capture(slot, row)
            final = held["final"][index] = row.prefilled == len(row.prompt)
            row.told = True
            if admitted.laned:
                held["places"][index] = self._place(row, end - len(piece))
            elif (told := held.get("history")) is not None:
                # Its history its prompt and every draw, a waiting one's last (`Row.unfed`) among them.
                history = row.prompt if row.unfed < 0 else np.append(row.prompt, row.unfed)
                told[index, capacity - len(history):] = history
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
        drawn = self.programs.row_keys(keys, seeds, seeded, folds, continuations)
        return admission_of({**self.programs.named(held), "keys": drawn}, admitted.fields)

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

    def _settle(self, *, landing: bool = True) -> None:
        """Read the last call's draws (`_drawn`), and put what earlier steps copied off the device where it is
        kept: all of it, or without `landing` what has come home, a step waiting for no copy
        (`serving_moves.Places.land`)."""
        self._drawn()
        for places in self._places.values():
            places.land(None if landing else ())

    def _drawn(self) -> None:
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
        error, told, ran, step, launched, start, _ = self._pending
        waited = not (isinstance(told.words, Settled) and told.words.is_ready())
        failed, draws = told.read(held_here(told.words))
        self._pending, now = None, time.perf_counter()
        self.programs.padding.ran(step, launched, now, waited=waited)
        if failed:
            try:
                jax.tree.map(held_here, error).throw()
            except BaseException as failure:
                self.fail(failure)
                raise
        drew: dict[int, Row] = {}
        if draws is None:
            return
        if self.survival is not None and draws.offered is not None and draws.matched is not None:
            # Of the rows still in the seats they ran in: one preempted since draws its blocks again.
            live = [place for place, row, seat in ran
                    if row.seat == seat and self._rows.get(row.slot) is row]
            self.survival += Survival.of(len(self.survival.offered), draws.offered[:, live],
                                         draws.matched[:, live], int(draws.drawn[:, live].sum()))
        # Python's own numbers, made of every row's at once: a step of many rows waits on this loop.
        columns = [leaf.tolist() for leaf in (
            draws.drawn, draws.stopped, draws.token, draws.behavior, draws.raw)]
        pending = None if draws.pending is None else draws.pending.tolist()
        for step, (drawn, stopped, tokens, behavior, raw) in enumerate(zip(*columns, strict=True)):
            for place, row, seat in ran:
                slot = row.slot
                # A row that left its seat since, or was seated again, draws these tokens again itself.
                if row.seat != seat or self._rows.get(slot) is not row:
                    continue
                took = drawn[place]
                if not any(took):
                    continue
                if row.ticket.first is None:
                    row.ticket.first = now
                given = tokens[place], behavior[place], raw[place]
                if not all(took):
                    given = [list(itertools.compress(part, took)) for part in given]
                if not row.tokens:
                    row.began = start + step
                row.tokens += given[0]
                row.behavior += given[1]
                row.raw += given[2]
                row.unfed = row.tokens[-1] if pending is not None and pending[step][place] else -1
                row.acceptance = None if draws.acceptance is None else draws.acceptance[step, place]
                if draws.head_ids is not None and draws.head_log_probs is not None:
                    row.head_ids.extend(draws.head_ids[step, place, took])
                    row.head_log_probs.extend(draws.head_log_probs[step, place, took])
                drew[slot] = row
                if stopped[place] or len(row.tokens) >= row.budget:
                    del self._rows[slot]
                    self._served.append((row.group, row.read, start + step - row.began + 1, start + step + 1))
                    self._kept_history(slot, row)
                    self.rows.release(row)
                    del drew[slot]
                    row.streamed()
                    self._finish(row, terminated=bool(draws.ended[step, place]))
        written = self.sizes.written
        for row in drew.values():
            row.held = min(row.held, row.length + len(row.tokens) + written)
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

    @interrupts_held()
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


def _read_ended(server: weakref.ref[Server]) -> None:
    """Wake whoever waits for `server`, a read of its prefix store ended, where it is not gone."""
    if (held := server()) is not None:
        held._wake()


def _nothing() -> None:
    """No engine to wake."""
