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
are the fewest power-of-two rows that hold them (`admission_share`) at a
`SHAPE_BUCKETS` width capped at the capacity, so a server compiles one
program per prompt bucket plus the decode-only one. Where every layer reads
the tokens before it from the cache alone (`Server._lane_refusal`), the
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
pages as its draws reach them, as vLLM's blocks are taken, and a pool whose
caller names no size starts small and doubles as its rows' pages need, so a
short request holds a short row; a pool at its most preempts the row seated
last, which prefills its prompt and draws again and draws on from them. A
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
import math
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

from dew._coordination import first_ready
from dew._hashing import array_fingerprint
from dew._records import JSON
from dew._rime.rows_dispatch import target_sm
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
    prefix_rows,
    split_donated,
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
    DenseRows,
    NextPiece,
    PagedRows,
    Row,
    Rows,
    Shared,
    Ticket,
    admission_counts,
    admission_of,
    admitted_writes,
    group_spans,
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
from dew.nn.kernels import restarts
from dew.nn.kernels.generation import Choice
from dew.nn.kernels.options import shapes_of
from dew.nn.kernels.selection import forced
from dew.nn.kv_cache import GROUPS, ROUNDING_KEYS, ROW_CURSORS, SCALES, TABLE, leaf_name, pooled_in, row_axis
from dew.nn.numerics import Numerics
from dew.nn.progress import END, Progress
from dew.nn.projections import Members, pack_projections, packed_layout
from dew.nn.protocols import BlockDrafting, CrossAttending, ProjectionGroup, StagedStacks
from dew.nn.visibility import with_served_blocks
from dew.sampling.decoding import Finishing, LogitsTransform, StopStrings
from dew.sampling.guided import Grammar
from dew.sampling.strategies import Sample
from dew.sampling.text import Generation, Sampling, check_inputs, decoded_rows, refuse_closed_holes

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
        self._stirred, self._woken = threading.Event(), threading.Event()
        """Set by a submission, a withdrawal or a reload (`_stir`): the first cleared as each step begins, the
        second set as each read ends too, for whoever waits to look again (`wait_for_reads`)."""
        self._reads: tuple[Row, ...] = ()
        """The requests a last step with nothing to run left its prefix store at work for (`awaiting`)."""
        self.admitting: Callable[[], contextlib.AbstractContextManager[None]] = contextlib.nullcontext
        self._rows: dict[int, Row] = {}
        self._pending: _InFlight | None = None
        """The call in flight, whose draws the next step reads (`_settle`)."""
        self.rows = rows
        self.grammar = grammar
        self.prefix_hits = 0
        """The number of prompt tokens served from shared prefix pages instead of prefilled."""
        self.preempted = 0
        """The rows a pool at its most pages preempted so a row seated before them drew on (`_grown`), each
        prefilled again with its draws and drawing on from them."""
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
                                                                self._held_tables))
        """What it compiled over its cache, and runs."""
        self.prefill_mesh, self._local = prefill_mesh, self.programs.local
        self.pooled = self.programs.pooled
        """Whether the server's mesh spans several processes, which step it together (`run`, `step`), every
        step agreed among them (`Programs.agreed`); an `Engine` steps a server of one process."""
        with self.programs.context():
            self._hold_layout(model, variables)
            shapes = self.programs.shapes(model, variables)
            rows.check(shapes.decoder)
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
                self._mix(shapes.decoder.cache)
            elif isinstance(rows, DenseRows) and rows.chunk is not None and prefill_mesh is None:
                raise ValueError(f"chunked prefill over a dense cache runs in the mixed admitting step, "
                                 f"which this model cannot take: {self.mixed_refusal}")
            else:
                _log.info("the admitting step prefills in a forward of its own: %s", self.mixed_refusal)
            self.programs.open(model, shapes, variables)
            self._open()
            self.programs.open_movers(self._state_shapes)

    @property
    def progress(self) -> Progress:
        """The run's progress a model that reads one draws at, moved by `reload` with the weights."""
        return self.programs.progress

    def prepare(self, prompts: Iterable[int | Prompt] = ()) -> None:
        """Compile now what serving would wait on as it met it: the decoding step, and the admitting step for
        `prompts`, each a count of tokens or a prompt as `submit` takes it, seated alone and as many as a step
        seats of a burst that fills the server (`serving_sizes.Padding`), both over every size the server's
        pool grows to (`PagedKV.pages`), with the moves between them.
        They read every slot of every row and feed each the plan's whole block, so a served step waits on no
        compile, however far its rows draw and however many come together. A step that reads fewer slots, runs
        fewer rows or seats another number compiles behind them once they have spent as long in its place as
        its compile takes (`serving_sizes.Padding`). A repeatable server, whose steps run what their batch
        alone takes, waits for each: it compiles every one here. What a step compiles for is a
        prompt's length and whether it carries image or block groups: name one of each that matters, a
        program each. A request with a count of passes of its own still compiles at its first step.
        Prefills on a mesh of their own compile too, and none runs. Serialize it with `step`, as `reload` is;
        over several processes every process prepares alike."""
        self.programs.drained()
        named = [np.zeros(prompt, np.int32) if isinstance(prompt, (int, np.integer)) else prompt
                 for prompt in prompts]
        rows = [self._prepared(prompt, 0, 0, 0) for prompt in named]
        paged = self.rows if isinstance(self.rows, PagedRows) else None
        # Each process has read prompts of its own: where these may part from them is `_pieces`' (`reaches`).
        kept = [() if paged is None else paged.boundaries(row) for row in rows]

        def admitted(fitted: bool) -> dict[AdmittedSize, set[Held]]:
            """The steps of each prompt's pieces, where `fitted` as serving would cut them in the room the
            devices have now, beside rows that draw and beside none, whose step runs them alone."""
            if self.sizes.lane is not None:
                return self._lanes_taken([len(row.prompt) for row in rows], self.admission, counted=False)
            sizes: dict[AdmittedSize, set[Held]] = {}
            for alone in {False, self.sizes.iterates}:
                for size, held in self.sizes.admitted(
                        [(row, self._pieces(row, reaches=len(row.prompt) if self.reuses_prefixes else 0,
                                            kept=ends, fitted=fitted, alone=alone))
                         for row, ends in zip(rows, kept, strict=True)], self.admission).items():
                    sizes.setdefault(size, set()).update(held)
            return sizes

        # What the room is judged by compiles at once, before each is judged in turn: one prompt's steps, and
        # two's where every number compiles.
        judges = 2 if self.sizes.repeatable else 1
        self.programs.judged(size for size in admitted(fitted=False) if size.rows <= judges)
        sizes = admitted(fitted=True)
        fitting: list[AdmittedSize] = []
        for _, more in itertools.groupby(sorted(sizes, key=lambda size: (size[1:], size.rows)),
                                         key=lambda size: size[1:]):
            fits: list[AdmittedSize] = []
            if not self.sizes.repeatable:
                # One prompt, and the most the devices have room for of what a full burst's steps take.
                one, *_ = every = self._in_a_burst(list(more))
                if (most := self.programs.fitting(every[::-1])[0]) is not None:
                    fitting += dict.fromkeys((one, most))
                continue
            # As many rows as a step has room for, worked up to from one as a step does.
            for size in more:
                if self.programs.fitting([size, *reversed(fits)])[0] != size:
                    break
                fits.append(size)
            fitting += fits
        self.programs.prepare({size: sizes[size] for size in fitting})

    def _mix(self, cache: Mapping) -> None:
        """Run each admitting step as one mixed forward over the rows' `cache`, its prompts in lanes where
        they may lie so (`_lane_refusal`)."""
        self.rows.placement = dataclasses.replace(self.rows.placement, mixed=True)
        if (refused := self._lane_refusal(cache)) is not None:
            _log.info("an admitting step pads its prompts to one width: %s", refused)
            return
        self.sizes.lane = LEAST_PIECE
        self.rows.placement = dataclasses.replace(self.rows.placement, continuing=True)

    def _lane_refusal(self, cache: Mapping) -> str | None:
        """Why an admitting step does not lay its prompts in lanes (`StepSizes.lane`), or None: pieces of one
        prompt share a forward only where each layer reads the tokens before a piece from the keys the forward
        writes first, its `cache` holding nothing else of a row's, and each query reads them where they lie (a
        work list of Rime's decode, `KVStore.attends_rows`): another kernel reads a copy of the row's cache a
        piece. Prediction depths seed their own layers after them, in a call of a row a piece
        (`_drafting_admitted`), so they read the pieces before from the pool alone, whose pages they name
        alike; a block drafter keeps states of a prompt's last tokens besides, which no piece hands on."""
        leaves, pooled = jax.tree_util.tree_leaves_with_path(cache), pooled_in(cache)
        held = {str(leaf_name(path)): leaf.dtype for path, leaf in leaves}
        keys = {"cached_key", "cached_value", *SCALES}
        more = held.keys() - {*keys, TABLE, *ROW_CURSORS}
        own = any(leaf_name(path) in keys and not pooled(path) for path, _ in leaves)
        reads = target_sm() is not None and forced(Choice.ATTENTION) in (None, "rime") and (
            "cached_key" in held and held["cached_key"].itemsize <= 2)
        refusals = {
            "its caller names the prompts a step takes": not self.sizes.spreads,
            "its rows draft, over keys that lie in no pool": own and self.rows.placement.plan is not None,
            "its drafter drafts a block": isinstance(self.model, BlockDrafting) and self.model.drafts_blocks,
            "it computes a prompt whole": not self._splits,
            f"its layers keep a row's {', '.join(sorted(more))}": bool(more),
            "its attention reads a copy of a piece's row": not reads}
        return next((why for why, refused in refusals.items() if refused), None)

    def _lanes_taken(self, prompts: Sequence[int], most: int, *, counted: bool
                     ) -> dict[AdmittedSize, set[Held]]:
        """The admitting steps `prompts`, each of so many tokens, take where they lie in lanes, and what each
        reads and runs: each prompt's come alone, beside rows drawing in every other slot, and `most` of them
        come together, in turn, to a server that draws nothing."""
        steps = [([tokens], self.slots - 1) for tokens in {*prompts}]
        if prompts:
            steps.append((list(itertools.islice(itertools.cycle(prompts), most)), 0))
        found = {}
        for alike, drawing in steps:
            ends = [list(itertools.accumulate(map(self.sizes.lanes, alike[group::self.groups])))
                    for group in range(min(self.groups, len(alike)))]
            counts, _ = self._fewest_lost(ends, max(alike), drawing=drawing)
            found[self.sizes.laned(counts[0], counted=counted)] = {self.sizes.whole}
        return found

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
                                                   self.sizes.iterations(None), groups=self.groups)
        counts = self.sizes.lane_counts(max(group[-1] for group in ends))
        fewest = min(counts, key=lambda count: lost(count, lane))
        return [count for count in counts if count <= fewest], lost

    @functools.cached_property
    def _cuts(self) -> bool:
        """Whether a step may cut the prompts it takes where that loses them and the rows beside them less
        (`_least_lost`): where its caller names no `chunk`, and a prompt prefills in pieces in the forward its
        rows draw in."""
        return self._splits and self.rows.chunk is None and self.mixed_refusal is None

    def _least_lost(self, left: Sequence[Sequence[int]], width: int, *, drawing: int, counted: bool,
                    cuts: bool) -> tuple[list[int], int, Callable[[int, int], float] | None]:
        """The numbers of prompts a group's share of a step may take of those with so many tokens `left`, the
        most first, up to the one that loses them and the `drawing` rows beside them least between them; what
        each is padded to, the `width` that holds each one's next piece or, where the step `cuts` them, a
        narrower that loses them less; and what each number at each width loses
        (`serving_sizes.Padding.lost_in_rows`).

        Every number, and None, where a step takes as many as it may: a server told how many or whose steps
        hang on no clock (`StepSizes.spreads`), and rows at their own counts of a loop's passes (`counted`),
        whose steps compile before them, one a count."""
        counts = admission_counts(max(map(len, left)), self.sizes.share)
        if counted or not self.sizes.spreads:
            return counts, width, None
        # Until steps have been timed an iteration is taken to last as long as the longest prompt's tokens,
        # however far a step cuts them.
        lost = self.programs.padding.lost_in_rows(
            left, drawing, shape_bucket(max(map(max, left)), LEAST_PIECE), self.sizes.iterations(None),
            groups=self.groups)
        doublings = ((width - 1) // LEAST_PIECE).bit_length() if cuts else 0
        widths = [width, *(LEAST_PIECE << power for power in reversed(range(doublings)))]
        fewest, rows, least = math.inf, counts[0], width
        for padded in widths:
            at_width = math.inf
            for count in counts:
                # Fewer rows at a width lose less down to some count, and more past it. Taken so: a second
                # such count past the first would be missed, a worse choice of a step and never a wrong one.
                if (loses := lost(count, padded)) > at_width:
                    break
                at_width = loses
                if loses < fewest:
                    fewest, rows, least = loses, count, padded
        return [count for count in counts if count <= rows], least, lost

    def _in_a_burst(self, sizes: list[AdmittedSize]) -> list[AdmittedSize]:
        """Of `sizes`, an admission at each count of rows up to as many prompts as come together, the fewest
        first, those up to the count a step of theirs takes (`_least_lost`); each, where they lie in lanes, as
        `_lanes_taken` chose them."""
        if self.sizes.lane is not None:
            return sizes
        most, width = sizes[-1].rows, sizes[0].piece.width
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
        if self.sizes.block == 1:
            raise ValueError("a server whose rows sample a token a step drafts none to price; build it from "
                             "a task whose sampling's strategy is Speculative")
        if self._released:
            raise ValueError("a released server holds no cache to time a step over: reload its weights first")
        if not self.idle():
            raise ValueError("a server times its steps to price a draft while it serves nothing: ask it "
                             "before its first request, or once its requests have ended")
        took = []
        for tokens in (1, self.sizes.block):
            seconds, self._resident, self._carried, failed = self.programs.seconds(
                self.sizes.whole._replace(tokens=tokens), self.variables, self._resident, self._carried)
            self._stopped(list(range(self.slots)))
            if failed.get() is not None:
                self.release()
            failed.throw()
            took.append(seconds)
        one, whole = took
        return max(0.0, whole - one) / ((self.sizes.block - 1) * one)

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
        # A server over several processes releases with no request on any of them, where one releasing
        # alone beside a process still holding one discarded the buffers their next step reads.
        if not self.idle():
            raise ValueError("a server releases its cache and weights with no request running or waiting on "
                             "any process it spans; settle them (run) first")
        # Each array's shape, dtype and placement alone: the weights' are what `reload` places the next
        # weights by.
        self.programs.bindings.clear()
        self.variables = abstract(self.variables)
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
        if self.sizes.repeatable:
            if not self.idle():
                raise ValueError("a batch begins with no request running or waiting on any process its "
                                 "server spans; settle them (run) first")
            self._anew()
        within, self._batched = self._batched, True
        try:
            yield
        finally:
            self._batched = within

    def _anew(self) -> None:
        """Begin a batch of a repeatable server, no row seated, from what it opened with: no page named by an
        earlier prompt, every page free in one order, and a pool of the size it opened with, whose programs it
        keeps as it does those of each size it grew to (`Programs.restarted`)."""
        self._seated_again()
        if isinstance(self.rows, PagedRows) and self.rows.restarted():
            self._resident, self._carried = abstract(self._resident), abstract(self._carried)
            self.programs.restarted()
            self.model = self.programs.over.model
            if not self._released:
                with self.programs.context():
                    self._open()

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
        self._served: list[tuple[int, int]] = []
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
            entries = rows.states * self.groups

            def store(path, leaf):
                # Each entry where a slot's row is: a run's bank holds its layers first (`row_axis`).
                axis = row_axis(path)
                return jnp.zeros((*leaf.shape[:axis], entries, *leaf.shape[axis + 1:]), leaf.dtype,
                                 device=leaf.sharding)

            self._states = jax.tree_util.tree_map_with_path(
                store, prefix_rows(joined(self._resident, self._carried).decoder))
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
                fitted: bool = False, alone: bool = False) -> dict[Piece, bool]:
        """The pieces `row`'s prompt prefills in from its token `start` on, each ending where a step's does
        (`piece_end`), at the boundaries `kept` past which its state is kept among them
        (`PagedRows.boundaries`), and, where pages computed before may hold any of its tokens up to `reaches`,
        from each page's end there, and to each where it may part from them (`Pages.parting`); and whether one
        of that size ends no prompt, which a step may then run alone (`Dense.alone`). Each is cut, where
        `fitted`, to what the devices have room for now of the step that runs it, `alone` where it may."""
        if self.sizes.lane is not None:
            return {self.sizes.piece([(start, len(row.prompt), 0)]): False}
        length, rows, spans = len(row.prompt), self.rows, group_spans(row.groups)
        stateful = isinstance(rows, PagedRows) and rows.stateful
        begins = {start}
        if isinstance(rows, PagedRows):
            size = rows.pages[0].size
            begins |= {end for end in range(size, min(length, reaches + 1), size) if end > start}
        fields = tuple(sorted(row.groups))

        def sized(begin: int, ends: Callable[..., int]) -> tuple[int, Piece]:
            end, pad = ends(), rows.chunk or 0
            while True:
                piece = self.sizes.piece([(begin, end, pad)])
                size = AdmittedSize(1, piece, fields, row.passes is not None, alone and end < length)
                fits, known, _ = self.programs.fitting([size]) if fitted else (size, {}, None)
                if fits is not None:
                    return end, piece
                if (cut := shorter(size, ends(cut=1) - begin, known)) is None:
                    return end, piece
                pad = cut_piece(ends, begin, end, cut)
                end = ends(cut=pad)

        def ends(begin: int, kept: Sequence[int], *, shares: bool = False) -> Callable[..., int]:
            return functools.partial(piece_end, length, begin, chunk=rows.chunk, spans=spans, kept=kept,
                                     least=rows.least(shares) if self._splits else length)

        pieces: dict[Piece, bool] = {}
        for parting in begins - {start} if stateful else ():
            end, piece = sized(start, ends(start, (parting,)))
            pieces[piece] = pieces.get(piece, False) or end < length
        met: set[tuple[int, bool]] = set()
        for begin in begins:
            # Past pages it shares, unless its slot holds its drafter's states after them (`Row.ran`).
            shares = begin > row.ran and not stateful
            while begin < length and (begin, shares) not in met:
                met.add((begin, shares))
                end, piece = sized(begin, ends(begin, kept, shares=shares))
                pieces[piece] = pieces.get(piece, False) or end < length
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
        with restarts.within(restarts.spanned(mesh)), task.pinned():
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
        # Checked on the stored layers, a row at a time, and laid out as the server opened.
        sites, staged, served = self._scanned
        # A tree laid out as the served one already, leaf for leaf (a one-stage state's next snapshot), is
        # checked whole where it lies, its banks never cut and stacked again; any other layout is cut onto
        # its layers first.
        laid_out = staged and [path for path, _ in jax.tree_util.tree_flatten_with_path(variables)[0]] == [
            path for path, _ in jax.tree_util.tree_flatten_with_path(self._source_shapes)[0]]

        def laid() -> Variables:
            if progress is not None and (progress.updates is None) != (self.progress.updates is None):
                raise ValueError("a server serves the run's end or a run's progress, as it was built; build "
                                 "it from a task at a run's progress (LMObjective.policy) to serve a run's "
                                 "versions")
            with self.programs.context():
                if laid_out:
                    incoming = checked(variables, self._source_shapes, self._held_tables)
                else:
                    # Each row where it lies, cut from a bank only as it is read (`StoredRow`).
                    incoming = checked(stored_layers(self.model, variables, lazily=True),
                                       self._layered_shapes, self._held_tables)
                    if staged:
                        incoming = checked(restaged(sites, incoming, served, stack=Stacked),
                                           self._source_shapes, self._held_tables)
            # A host table handed at another placement's padding holds zeros past its rows (row 19475).
            return zero_padded(incoming, self._source_shapes, self._held_tables)

        incoming = admitted(laid, pooled=self.programs.pooled)
        # No copy of the weights is formed first: a run's rows are stacked (`Stacked`, row 19581) and a packed
        # group's members joined (`Members`, row 19308), each cast, in the one write that places the leaf, on
        # the served placement (`reloaded`, row 10822); a prefill mesh's copy is placed from it on its own.
        # Both lie before either is served, on every process, so a reload that fails leaves the server on the
        # weights, the rows and the cache it had (row 19428).
        packed = pack_projections(incoming, self._weight_groups, Members)

        def placed() -> tuple[Variables, Variables | None]:
            held = reloaded(packed, self.variables, borrowed=borrowed)
            return held, None if self.programs.apart is None else self.programs.apart.copied(held)

        (served, copied), _ = self.programs.agreed("reloaded weights", placed, lambda _: None)
        with self.programs.context():
            opening = self._store_opening(served, self.progress if progress is None else progress)
        self._seated_again()
        self.variables = served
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

    def _session(self, session: str, *, closes: bool) -> None:
        if isinstance(self.rows, PagedRows):
            self.rows.sessions.say(session, closes=closes)
            self._stir()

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
        the prefix store: where nothing else is left to do it returns, `awaiting` one."""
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
            if part := max(held["part"] for held in said):
                # A pool its rows' pages outgrow grows on every process, which then seat again (`_seated`).
                self._grow_pool(part, self._larger_sizes(said))
                continue
            self.programs.agreed_ready = all(held["ready"] for held in said)
            steps = held_by_all(held["decodes"] for held in said)
            self.programs.narrowest = 1 if self.sizes.repeatable else min(
                (step.rows for step in steps), default=self.sizes.group)
            if not any(held["busy"] for held in said):
                # Nothing to run anywhere: the host reads the last call's draws, and the slots of rows
                # withdrawn are free for the next seating (row 17650: held until a step that ran, an empty
                # call a request seated after paid first).
                self._settle()
                self._retiring.clear()
                return
            if any(held["running"] for held in said):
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
            admission = self._admit([waiting if group in admitting else []
                                     for group, waiting in enumerate(pending)], size)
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
                call, self.variables, self._resident, self._carried)
            # On its way home as it is made, so the step that reads it waits for no copy.
            told.words.copy_to_host_async()
            made = _InFlight(error, told, ran, self.programs.step_of(call), launched)
            self._capture(captures)
            self._captures = []
        if timed is not None:
            self.programs.padding.timed(timed[0], max(held["took"] for held in said))
        if ahead := max(held["ahead"] for held in said):
            self.programs.compile_ahead(ahead, self._larger_sizes(said))
        self.programs.call_ahead(said, call, waiting_step)
        self.steps += self.sizes.iterations(call.size)
        self._settle(landing=False)
        # The call just made draws nothing at a withdrawn row's slot (`_stopped`), and the one before it has
        # been read: the slot is free for the next seating.
        self._retiring.clear()
        self._pending = made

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
                    held["slots"][index], held["places"][index], held["opens"][index] = lane[:3]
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
        every request it holds settles with the failure (`fail`), which `run` raises."""
        try:
            while any(self.programs.agreed("serving run", self._busy, bool)[1]):
                self.step()
                self.wait_for_reads()
            self._settle()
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
        waits only for the call in flight to be read (`_retiring`), which `step` reads and seats again.

        Before it seats, each drawing row takes the pages its next call's draws reach (`_grown`), a pool at
        its most preempting the rows seated last. Where a pool that grows lacks them, or lacks a waiting
        request's while a slot is free, it seats nothing more and asks for the part that holds them (`part`,
        0 for none), which every process grows its pool to before it seats again (`step`): once every process
        has a larger pool's programs ready (`Programs.grows`), a waiting request keeping its place until then
        unless nothing runs. `ahead` is the part to compile behind the steps (`Programs.foreseen`). `reach` is
        the most slots one of its rows holds once the call runs, which a decoding step reads to
        (`Dense.reach`)."""
        retired, self._unseated = [*self._unseated, *self._retired()], []
        self._waiting.check()
        if isinstance(self.rows, PagedRows):
            self.rows.sessions.settled([*self._rows.values(), *list(self._waiting.queue)])
        part = self._grown(retired)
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
        seated = [] if part else self.rows.seat(self._waiting.queue, free, room, self._claimed)
        if not part:
            self.rows.prefetch(self._waiting.queue, self.slots)
        if (not part and isinstance(self.rows, PagedRows) and self.rows.short
                and self.rows.pages[0].count < self.rows.most
                and (self.programs.grows or not (self._rows or seated or self._retiring or self._holding))):
            part = self.rows.wanted(self.rows.short)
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
        moves = self._compacted()
        pending: list[list[tuple[int, Row]]] = [[] for _ in range(self.groups)]
        prefilling = self._prefilling()
        for slot, row in prefilling:
            if len(pending[slot // size]) < share:
                pending[slot // size].append((slot, row))
        # Each group's rows that go on this step, oldest first, by their next pieces.
        pieces = [[group, [self._next_piece(row) for _, row in waiting]]
                  for group, waiting in enumerate(pending) if waiting]
        # Whether a seated row runs a count of a looped model's passes of its own (`Row.passes`).
        counted = any(row.passes is not None for row in self._rows.values())
        # Whether work is left once the seating dropped each request cancelled as it waited (row 17725: read
        # before it, a cancelled request's place in the queue launched a call that drove no row).
        busy = self._busy()
        # A row still prefilling was due no more than its next piece reaches.
        reach = [row.due for row in self._rows.values()]
        reach += [self._due(row, self._next_piece(row).end) for _, row in prefilling]
        return pending, {"busy": busy, "pieces": pieces,
                         "restores": [list(pair) for pair in self._restores], "counted": counted,
                         "retired": retired, "running": len(self._rows), "retiring": bool(self._retiring),
                         "holding": bool(self._holding), "part": part, "ready": self.programs.larger_ready(),
                         "ahead": self.programs.foreseen(), "deepest": self._deepest(),
                         "drawing": len(self._rows) - len(prefilling), "served": list(self._served),
                         "decodes": [list(held) for held in sorted(self.programs.over.decodes)],
                         "admits": ({repr(size): [list(held) for held in sorted(compiled)]
                                     for size, compiled in list(self.programs.over.admits.items())}
                                    if self.pooled or any(pending) else {}),
                         # Before what is refused: with none behind, that holds what the last one was.
                         "calls_behind": self.programs.compiles_behind, "refuses": self.programs.refuses(),
                         "took": 0.0 if (last := self.programs.padding.last) is None else last[1],
                         "moves": moves, "rows": self._highest(), "packed": self._fullest(),
                         "reach": max(reach, default=0)}

    def _prefilling(self) -> list[tuple[int, Row]]:
        """Each seated row whose prompt has pieces left, with its slot."""
        return [(slot, row) for slot, row in self._rows.items() if row.prefilled < len(row.prompt)]

    def _highest(self) -> int:
        """How many slots of its group the highest of this process's rows takes, which a step runs
        (`StepSizes.run`)."""
        return max((slot % self.sizes.group + 1 for slot in self._rows), default=0)

    def _fullest(self) -> int:
        """The most rows a group of this process's holds, whose highest takes that many slots once moved down
        (`_compacted`)."""
        if self.groups == 1:
            return len(self._rows)
        return max(Counter(slot // self.sizes.group for slot in self._rows).values(), default=0)

    def _compacted(self) -> list[list[int]]:
        """Move rows down to their groups' lowest free slots where the steps then run fewer (`StepSizes.run`),
        and say which, `[from, to]` each, for every process to move on its devices (`serving_kernel._moved`),
        once a step that runs fewer than they take is compiled (`Programs.narrowest`), and the move with it.
        New rows take the lowest slots, so rows sit high only as those below them end, and moving them once
        their count halves moves no more rows than ended since. A slot a call in flight or a capture still
        reads (`_retiring`, `_holding`) takes none."""
        size = self.sizes.group
        fits = self.sizes.run(self._fullest())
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
        placement = self.rows.placement
        fed = admitted_writes(placement.plan, mixed=placement.mixed)
        return end if end < len(row.prompt) else min(row.most, end + fed)

    def _sized(self, said: Sequence[Mapping]
               ) -> tuple[AdmittedSize | None, tuple[int, ...], Lacking | None]:
        """The size of this step's admission of the pieces every process said wait (`_seated`), and the groups
        whose rows it takes: as many of each group's as the devices have room for the step's workspace beside
        what lies there (`Programs.fitting`) and as lose them and the rows that draw least (`Padding`), each
        cut to a width where that does (`_least_lost`), the oldest first, the rest a later step's; where one a
        group is already too many, the group's alone whose row was seated first. Where that one row's own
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
        self.programs.padding.served.extend(tuple(each) for held in said for each in held["served"])
        self._served.clear()

        def taken(groups: Iterable[int], rows: int | None = None) -> list[NextPiece]:
            """The first `rows` pieces that wait in each of `groups`, each as much of its prompt as the step
            reads of any (`cut`), or the shortest it can be."""
            return [piece._replace(end=min(piece.end, max(piece.least, piece.start + cut)))
                    for group in groups for piece in waiting[group][:rows]]

        def sized(rows: int, groups: tuple[int, ...]) -> AdmittedSize:
            if self.sizes.lane is not None:
                return self.sizes.laned(rows * bool(groups), counted=counted)
            pieces = taken(groups, rows)
            return AdmittedSize(
                rows, self.sizes.piece([(piece.start, piece.end, piece.most) for piece in pieces]),
                tuple(sorted({name for piece in pieces for name in piece.fields})), counted,
                # Pieces that end no prompt, where no row draws, run no iteration after them.
                self.sizes.iterates and not drawing and not any(piece.final for piece in pieces))

        groups: tuple[int, ...] = tuple(sorted(waiting))
        if not groups:
            return sized(0, groups), groups, None
        self.programs.asked_again(said)
        every, stands = [piece for rows in waiting.values() for piece in rows], not self.sizes.repeatable
        longest = cut = max(piece.end - piece.start for piece in every)
        if self.sizes.lane is not None:
            counts, lost = self._fewest_lost(
                [list(itertools.accumulate(self.sizes.lanes(piece.end - piece.start) for piece in rows))
                 for rows in waiting.values()], longest, drawing=drawing)
        else:
            counts, cut, lost = self._least_lost(
                [[piece.length - piece.start for piece in rows] for rows in waiting.values()],
                sized(self.sizes.share, groups).piece.width, drawing=drawing, counted=counted,
                cuts=self._cuts)

        def fitted(rows: Sequence[int], groups: tuple[int, ...]
                   ) -> tuple[AdmittedSize | None, Mapping[AdmittedSize, Sequence[Fit]], Lacking | None]:
            size, known, behind = self.programs.fitting(
                [sized(count, groups) for count in rows], said, beside=drawing > 0 and stands, waiting=(
                    self.sizes.waiting(taken(groups), lost) if stands else None))
            if behind is None or size is None or lost is None:
                return size, known, None if behind is None else Lacking(behind)
            sooner = lost(behind.rows, behind.piece.width) / lost(size.rows, size.piece.width)
            return size, known, Lacking(behind, 1 - sooner)

        size, known, lacking = fitted(counts, groups)
        first = min(groups, key=lambda group: (waiting[group][0].seat, group))
        if size is None and lacking is None and len(groups) > 1:
            groups = (first,)
            size, known, lacking = fitted((1,), groups)
        if size is None and lacking is not None:
            return sized(0, ()), (), lacking
        if size is None:
            piece = waiting[first][0]
            self._cut(first, piece, None if self.sizes.lane is not None else shorter(
                sized(1, groups), piece.least - piece.start, known))
            return None, (), None
        if self.sizes.lane is not None:
            return size, groups, lacking
        longer = [(group, piece) for group in groups for piece in waiting[group][:size.rows]
                  if piece.end - piece.start > size.piece.width]
        for group, piece in longer:
            self._cut(group, piece, size.piece.width)
        return None if longer else size, groups, lacking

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

    def _pieces_of(self, pending: Sequence[tuple[int, Row]]) -> Iterator[tuple[int, Row, int]]:
        """A group's `pending` rows' next pieces in the order its step takes them, each its row's, and the
        token it ends before: one a row, or where a step lays them in lanes each lane of the row's
        (`StepSizes.lane`), before the next row's."""
        for slot, row in pending:
            start, end = row.prefilled, self._next_piece(row).end
            stops = range(start, end, self.sizes.lane or end - start)[1:]
            yield from ((slot, row, stop) for stop in (*stops, end))

    @functools.cached_property
    def _splits(self) -> bool:
        """Whether a prompt prefills in pieces here: its model computes it so, and the rows a piece goes on
        from are read by the step or on the mesh that prefills it."""
        read = isinstance(self.rows, PagedRows) or self.sizes.apart or self.mixed_refusal is None
        return read and unserved_modes(self.model, chunked=True) is None

    def _grown(self, retired: list[int]) -> int:
        """Each drawing row's slots once the next call runs (`Row.due`: the slots its call writes,
        `written`, to its most), oldest seated first, and over a paged cache the pages they reach
        (`PagedRows.grow`). Where its group's part lacks them, a pool that grows asks for the part that
        holds them (returned; 0 where none is asked, and `_seated` seats nothing more), and one at its most,
        or whose larger size still compiles behind the steps (`Programs.grows`), preempts the row its group
        seated last (`_preempted`), as vLLM's scheduler preempts its newest request. A row none was seated
        after asks a pool that grows whether or not its programs are ready, and at its most gives way itself:
        a pool never holds less than a lone row's most (`PagedRows.refuse`)."""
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
            return 0
        short = [0] * self.groups
        for slot, row in sorted(reaching, key=lambda pair: pair[1].seat):
            if slot not in self._rows:
                continue
            while not rows.grow(row):
                last = max(((other, held) for other, held in self._rows.items() if held.group == row.group),
                           key=lambda pair: pair[1].seat)
                if rows.pages[row.group].count < rows.most and (self.programs.grows or last[0] == slot):
                    short[row.group] += rows.needed(row.due) - len(row.pages)
                    break
                self._preempted(*last, retired)
                self.preempted += 1
                if last[0] == slot:
                    break
        return rows.wanted(max(short)) if any(short) else 0

    def _grow_pool(self, part: int, sizes: Sequence[AdmittedSize]) -> None:
        """Grow each group's part of the pool to `part` pages or the least size past it compiled already,
        every process together (`step`): the server's programs those over the larger pool (`Programs.grown`),
        the ledgers' new pages free (`Pages.extend`), and the state moved onto it, every page where its table
        names it."""
        assert isinstance(self.rows, PagedRows)
        with self.programs.context():
            part, moved = self.programs.grown(part, sizes)
            for pages in self.rows.pages:
                pages.extend(part)
            _log.info("a server's pool grew to %d pages a group of rows, as its rows' draws reached them",
                      part)
            self._resident, self._carried = moved(self.variables, self._resident, self._carried)
        self.model = self.programs.over.model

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
                    Shared(slot % size, self._place(row, start), not row.told, tokens))
                row.told = True
        return found

    def _place(self, row: Row, token: int) -> int:
        """Where `token` of `row`'s prompt lies in its history (`Slots`): the request's own end at `capacity`,
        and a preempted row's draws, the last `resumed`, go on from there."""
        return self.capacity - (len(row.prompt) - row.resumed) + token

    def _deepest(self) -> int:
        """The tokens the deepest of this process's rows may feed in the next call's blocks: a row deepens by
        one a block at most (`dew.sampling.strategies.draft_depth`), past what it fed as the last read call
        left it, over the blocks of the call in flight and of the next."""
        block, opening = self.sizes.block, self.sizes.opening
        if opening is None:
            return block
        unread = self.decode_steps + (0 if self._pending is None else self._pending.told.iterations) - 1
        depths = [opening if row.acceptance is None else row.acceptance for row in self._rows.values()]
        return min(block, max((int(depth[2]) for depth in depths), default=1) + unread)

    def _waiting_sizes(self) -> dict[str, JSON]:
        """The admitting steps this process's rows still prefilling come to (`StepSizes.admitted`), and its
        waiting requests, as many as its slots, each by what is left of its prompt in each group of rows that
        may seat it, whichever's slot comes free: past the group's pages it shares now, past those it will
        once another row has written them (`Pages.promised`) or the prefix store read them (`Fetch.pages`;
        every full page of the prompt until the store has looked for them, begun or not: a request behind the
        one just seated was planned as if none were stored), and past any fewer of the store's, where a file
        proves gone or damaged (row 19582) or the deepest row state it holds lies at fewer, which its look
        says: what a pool compiled behind the steps is compiled for beside the calls made (`_sizes_said`)."""
        paged = self.rows if isinstance(self.rows, PagedRows) else None
        parts = () if paged is None else paged.pages
        stored = [part for part in parts if part.store is not None]

        def unread(row: Row) -> int:
            """The full pages the store may still read for a waiting row; one whose read has ended is told by
            the pages it left (`shared`), looked at after it."""
            if row.fetch is not None:
                return 0 if row.fetch.ready else row.fetch.pages
            return max((part.whole(len(row.prompt) - 1) for part in stored), default=0)

        def starts(row: Row) -> dict[tuple[int, tuple[int, ...]], int]:
            """Where a waiting `row`'s prompt may go on from, each with the boundaries it keeps a state past
            (`PagedRows.boundaries`), and how far a stored page may still take it from there."""
            read = unread(row)
            found: dict[tuple[int, tuple[int, ...]], int] = {} if parts else {(0, ()): 0}
            for part in parts:
                now = len(part.shared(row.prompt, row.salt)) * part.size
                kept = () if paged is None else paged.boundaries(row, part)
                partly = read * part.size if part.states is None or row.fetch is None else 0
                found[now, kept] = max(found.get((now, kept), 0), partly)
                if (later := max(part.promised(row.prompt, row.salt), read) * part.size) > now:
                    found.setdefault((later, kept), 0)
            return found

        # What a seated row shares its seat settled: its prompt goes on from where it is prefilled.
        prefilling = [row for row in self._rows.values() if row.prefilled < len(row.prompt)]
        waiting = list(self._waiting.queue)[:self.slots]
        if self.sizes.lane is not None:
            sizes = self._lanes_taken(
                [len(row.prompt) - row.prefilled for row in prefilling]
                + [len(row.prompt) - start for row in waiting for start, _ in starts(row)],
                len(prefilling) + len(waiting),
                counted=any(row.passes is not None for row in (*prefilling, *waiting)))
            return {"sizes": self._sizes_told(sizes)}
        rows = [(row, self._pieces(row, start=row.prefilled, kept=row.snapshots)) for row in prefilling]
        rows += [(row, self._pieces(row, start=start, reaches=reaches, kept=kept))
                 for row in waiting for (start, kept), reaches in starts(row).items()]
        return {"sizes": self._sizes_told(self.sizes.admitted(rows, len(prefilling) + len(waiting)))}

    @staticmethod
    def _sizes_told(sizes: Iterable[AdmittedSize]) -> JSON:
        """`sizes` as every process hears them (`_sizes_said`)."""
        return [[size.rows, [*size.piece], [*size.fields], size.counted, size.alone] for size in sizes]

    def _larger_sizes(self, said: Sequence[Mapping]) -> list[AdmittedSize]:
        """The admitting steps a larger pool is compiled for (`_sizes_said`), as any process `said` this step
        it grows or will: every process then says what its own prompts come to, in a round of their own,
        whether or not its own rows are short."""
        _, waiting = self.programs.agreed("a larger pool's steps", self._waiting_sizes, lambda held: held)
        return self._sizes_said(waiting, counted=any(held["counted"] for held in said))

    def _sizes_said(self, waiting: Sequence[Mapping], *, counted: bool) -> list[AdmittedSize]:
        """The admitting steps the `waiting` requests of every process come to (`_waiting_sizes`), at rows'
        own counts of a loop's passes too where a row drawing on any gives one (`counted`): of each piece,
        one prompt's step and that of as many of those that wait as one takes (`_in_a_burst`), as `prepare`
        compiles them, alike on every process."""
        sizes = {AdmittedSize(rows, Piece(*piece), tuple(fields), own, alone) for held in waiting
                 for rows, piece, fields, own, alone in held["sizes"]}
        if counted:
            sizes |= {size._replace(counted=True) for size in sizes}
        bursts = [self._in_a_burst(list(alike)) for _, alike in itertools.groupby(
            sorted(sizes, key=lambda size: (size[1:], size.rows)), key=lambda size: size[1:])]
        return sorted({size for burst in bursts for size in (burst[0], burst[-1])})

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
        row.restore, row.ran, row.snapshots, row.cut, row.prefetched = None, 0, (), None, False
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

    def _admit(self, pending: list[list[tuple[int, Row]]], admitted: AdmittedSize) -> Admission | None:
        """This step's admission of the `pending` pieces (`_seated`), at the size every process agreed on
        (`_sized`), None for no rows: padded to the fewest rows that hold every group's pieces, not to the
        whole admission, so a request arriving alone prefills one row. The admission's rows come group by
        group, as the slots do, and each names its slot within its group."""
        if not (share := admitted.rows):
            return None
        size, width, capacity = self.slots // self.groups, admitted.piece.width, self.capacity
        # This process's rows of the admission, its groups' in order (`local_groups`).
        chosen = [(position * share + index, *piece) for position, group in enumerate(self._local)
                  for index, piece in enumerate(itertools.islice(self._pieces_of(pending[group]), share))]
        for _, _, row, end in chosen:
            row.due = self._due(row, end)
        for _, _, row, _ in chosen:
            row.cut = None
        count = share * len(self._local)
        held = {name: np.full((count, *field.shape), field.fill, field.dtype)
                for name, field in self.programs.carries(width, admitted.fields).items()}
        keys: list[jax.Array | np.ndarray] = list(held.pop("keys"))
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
            if self.sizes.lane is not None:
                held["places"][index] = self._place(row, end - len(piece))
                held["opens"][index], row.told = not row.told, True
            else:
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
        error, told, ran, step, launched = self._pending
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
                    row.began = self.steps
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
                    self._served.append((row.read, self.steps - row.began + 1))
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
