"""A loop's stops (`RowStop`): which tokens of an inference call stop its passes at an exit threshold's gate,
and after which pass, by the gate's distribution of exits over the passes (`exit_log_distribution`), which
its training objective weighs the passes by (`looping.exit_objective`). One schedule runs a stop for every
driver of passes (`Stopping`, the standard loop's `looping._Passes.stopping`), each handing it only its pass,
its exit and what follows each pass; what the stop leaves (`Stopped`) is handed on by `stopped_on`. A
stopping pass runs over the documents still looping alone where its call allows (`compactable`,
`compacted`), each kept at its own slots and repacked into the fewest rows of its device's. A pass is
skipped, or run over one bucket of rows, under a switch whose branches' sows agree (`sown_switch`), the
switch a count of passes given per call skips its passes by too (`looping._Passes.counted_step`).

The drivers keep their callbacks and their caches and publications; the stop's state, its policy and the
rows it compacts are this module's.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import lift
from flax.linen.transforms import lift_direct_transform
from flax.traverse_util import flatten_dict
from jax.sharding import NamedSharding

from dew.batch import COORDINATES_FIELD
from dew.layout import Coordinates, coordinates as built_coordinates, real_slots
from dew.mesh import explicit_placement, kept_axes, mesh_axes

from ..attention_kernels import FLASH, FLASH_INFERENCE, FLASH_PACKED_SEGMENTS
from ..derivatives import zero_like
from ..inputs import AttentionMetadata
from ..mixer_base import PassKV
from ..kernels import generation
from ..nested import nested
from ..pass_rules import MemoryBank, SpanOffsets
from ..precision import at_least_fp32, softplus
from ..protocols import EXIT_PASSES, ReadsRows
from ..qsa import Kept
from ..sharding import (
    placed_for_map,
    placed_zeros,
    prefix_whole,
    resharded_as,
    rows_on_mesh,
    spec_partitions,
    typed_mesh,
    whole_along,
    with_partitions,
)

from .pass_published import PassPublished

if TYPE_CHECKING:
    from .decoder_stack import Loop

NEVER_EXITS = -1e4
"""The exit-gate logit a pass that did not run exits by: one a call's count left unrun
(`never_exiting`), or one a stop skipped (`Stopping.passes`). Its chance of exiting, `sigmoid` of
it, rounds to zero in every float a gate computes in, and so does its share of every later pass's log
survival, so its loss and entropy terms weigh nothing and stay finite."""


class PassExit(NamedTuple):
    """A pass's exit as a stop reads it (`RowStop.rule`): the states the head reads of it `[B, S, D]`
    (its normed exit state, the coda run on its output: `CausalTransformer.head_states`), and its
    exit-gate logit `[B, S, 1]`; either None where the loop computes none (a gate on the block's output
    reads no coda, a loop with no gate has no logit)."""

    states: jax.Array | None
    logit: jax.Array | None


@dataclasses.dataclass(frozen=True)
class RowStop:
    """Which tokens of an inference call stop its loop's passes, and after which pass: after each pass
    whose count from 1 is in `after`, `rule` maps the exits read so far, in pass order (`PassExit`, whole;
    one a stop skipped, every token stopped, a zero state that never exits), the last the one just read,
    to the tokens that have stopped `[B, S]` bool. A `slotted` rule (a loop's own threshold's,
    `gate_stop`) maps one exit for each pass but the last instead, each its gate logit alone
    (no states; `NEVER_EXITS` where the stop has not read it), then the exit just read, whole: one tree at
    every pass, which a scan of the passes hands it (`Stopping.rolls`). The tokens stopped: a row's
    together where it stops rows (a row's exit gate, `Loop.exit_by='row'`: a decision's rows, each a
    document of a packed window), or each token alone (a gate exiting by token). A stopped token keeps that
    pass's exit state, the layers after the block run on it once; each later pass runs only where some
    real token has not stopped, and under a row-wise stop in scoring over the batch rows still looping
    alone (`compacted`). A training step, a cached call, an initialization and a call collecting every
    pass's exit run every pass (`looping.run_loop`). A loop under an exit threshold stops at its gate's
    (`gate_stop`)."""

    rule: Callable[[Sequence[PassExit]], jax.Array]
    after: frozenset[int]
    slotted: bool = False

    def __post_init__(self):
        if not self.after or min(self.after) < 1:
            raise ValueError(f"a stop reads the exit after a pass, counted from 1, not after "
                             f"{sorted(self.after)}")


def exit_log_distribution(logits: Sequence[jax.Array]) -> jax.Array:
    """The log of each token's probability of exiting at each pass `[passes, B, S]`, from every pass's
    exit-gate logit `[B, S, 1]`: a pass's its hazard `sigmoid(logit)` times the chance no pass before it
    exited, the last pass's that chance after them all, its own logit read for nothing (Ouro's exit pdf,
    OuroForCausalLM.forward). Summed from the logits' log-sigmoids in at least fp32, so a hazard that
    rounds to one leaves the passes after it a finite log probability, whose gradient stays finite,
    where the probability's own log would be log 0; a loop of one pass exits there surely."""
    hazards = jnp.stack(logits)[:-1, ..., 0].astype(at_least_fp32(logits[0].dtype))
    kept = jnp.cumsum(-softplus(hazards), axis=0)
    before = jnp.concatenate([jnp.zeros_like(logits[0][None, ..., 0], kept.dtype), kept])
    return before + jnp.concatenate([-softplus(-hazards), jnp.zeros_like(before[:1])])


def never_exiting(logits: Sequence[jax.Array], ran: Sequence[jax.Array | bool]) -> tuple[jax.Array, ...]:
    """Every pass's exit-gate `logits` (`Looped.exit_passes`), each earlier pass's at `NEVER_EXITS` where it
    did not run (`ran`, a count of passes given per call, `looping.run_loop`'s `passes`): its share the last
    pass's, the pass the count stops at. A gate's last logit, the stack's own output's, is that pass's,
    which always runs."""
    if not logits or all(each is True for each in ran):
        return tuple(logits)
    if len(logits) - len(ran) not in (0, 1):
        raise ValueError(f"{len(logits)} exit-gate logits for {len(ran)} passes' exits")
    return (*(jnp.where(valid, logit, jnp.asarray(NEVER_EXITS, logit.dtype))
              for logit, valid in zip(logits[:len(ran)], ran, strict=True)), *logits[len(ran):])


def exit_choice(logits: Sequence[jax.Array], threshold: float) -> jax.Array:
    """The pass each token exits at under `threshold` (`Loop.exit_threshold`), from the exit-gate logits
    of every pass before the last: the first whose cumulative exit probability
    (`exit_log_distribution`) reaches it (`reached`), the last pass (`len(logits)`) where none before it does
    (OuroForCausalLM.forward's `exit_threshold`). Each pass's reach is read from its own and the earlier
    passes' logits alone, as a loop stopping its passes reads it (`looping._Passes.stopping`)."""
    choice = jnp.full(logits[0].shape[:-1], len(logits))
    for index in reversed(range(len(logits))):
        choice = jnp.where(reached(logits[:index + 1], threshold), index, choice)
    return choice


def reached(logits: Sequence[jax.Array], threshold: float) -> jax.Array:
    """Whether each token's cumulative exit probability through the last pass of `logits` (each earlier
    pass's and its own exit-gate logit) reaches `threshold`: its chance of exiting at one of them
    (`exit_log_distribution`, the pass after them read for nothing), summed."""
    chances = jnp.exp(exit_log_distribution([*logits, logits[-1]]))
    return jnp.sum(chances[:-1], axis=0) >= threshold


def gate_stop(loop: Loop) -> RowStop:
    """The stop a loop under an exit threshold runs at (`Loop.exit_threshold`): after every pass but the
    last, the tokens whose cumulative exit probability through it reaches the threshold (`reached`, as
    `exit_choice` reads it), a row's alike where its gate pools the row (`Loop.exit_by='row'`)."""
    assert loop.exit_threshold is not None, "a gate stops at its threshold"
    return RowStop(functools.partial(_gate_reached, threshold=loop.exit_threshold),
                   frozenset(range(1, loop.steps)), slotted=True)


def _gate_reached(exits: Sequence[PassExit], *, threshold: float) -> jax.Array:
    logits = []
    for held in exits:
        assert held.logit is not None, "a gate's stop reads each exit's gate logit"
        logits.append(held.logit)
    return reached(logits, threshold)


class Stopped(NamedTuple):
    """What a call's stop left once its passes ran (`Stopping.stopped`): each token's kept state
    `[B, S, ...]`, whether it stopped `[B, S]`, the pass it stopped at from 0 (the last for a token none
    stopped), and the batch rows each later pass ran `[steps - 1]` (0 where it ran none, the batch's own
    where it compacted none, else the rows its documents still looping were repacked into)."""

    kept: jax.Array
    exited: jax.Array
    chosen: jax.Array
    widths: jax.Array


@dataclasses.dataclass
class Stopping:
    """A call's `RowStop` as its passes run, and the one schedule they run by, a pass at a time (`ran_pass`,
    `read`), traced alone for each pass (`passes`) or once for a scan of them (`looping._Passes.stopping`),
    which the loop hands only its pass, exit and cache: its tokens stopped so far (`exited`), the pass each
    stopped at (`chosen`, the last for those none stopped), the state each keeps (`kept`), the gate logits
    of the exits its rule has read (`logits`, `[steps - 1, B, S, 1]`, `NEVER_EXITS` where unread), and the
    batch rows each later pass ran (`widths`).
    A token of no real row (`real`, a pass's padding) is never waited for. A pass compacting the call runs
    its documents still looping alone (`compacted`): each slot's document by its first slot (`heads`,
    `document_units`; None, each row its one unit), at most `cap` a source row, their real tokens first in a
    right-padded call (`trimmed`, its valid tokens; None otherwise, `call_units`), repacked within each group
    of rows the mesh axes `axes` split them into (`group_axes`: a device's each). Where `whole_rows` (a
    layer of the pass reads a document's row beyond it, `dew.nn.protocols.ReadsRows`), a pass runs each row
    holding a document still looping whole, every document beside it with it: a document moved beside
    another row's would read that row (row 17626)."""

    stop: RowStop
    steps: int
    real: jax.Array
    heads: jax.Array | None = None
    cap: int = 1
    trimmed: jax.Array | None = None
    axes: tuple[str, ...] = ()
    whole_rows: bool = False
    kept: jax.Array | None = None
    logits: jax.Array | None = None
    history: list[PassExit] = dataclasses.field(default_factory=list)
    """The exits an unslotted rule has read (`RowStop.slotted`), whole, in pass order."""
    widths: list[jax.Array] = dataclasses.field(default_factory=list)
    exited: jax.Array = dataclasses.field(init=False)
    chosen: jax.Array = dataclasses.field(init=False)

    def __post_init__(self):
        # Placed as the call's real tokens are (an Explicit row placement kept).
        self.exited = jnp.zeros_like(self.real, bool)
        self.chosen = jnp.full_like(self.real, self.steps - 1, jnp.int32)

    def reads(self, step: int) -> bool:
        """Whether the stop reads pass `step`'s exit (from 0)."""
        return step + 1 in self.stop.after

    @property
    def rolls(self) -> bool:
        """Whether the passes after the stop's first read may run under one scan (`looping._Passes.stopping`):
        its rule reads no exit before the one just read there, a slotted rule's one tree, or a stop that
        reads one pass's exit alone."""
        return self.stop.slotted or len(self.stop.after) == 1

    @property
    def first_read(self) -> int:
        """The pass (from 0) whose exit the stop reads first, before which none of its tokens has stopped."""
        return min(self.stop.after) - 1

    @property
    def done(self) -> jax.Array:
        """Whether every real token has stopped: no later pass runs."""
        return jnp.all(self.exited | ~self.real)

    def repacked(self) -> Repack:
        """Where a compacted pass runs each document still looping (`repacked`), each row whole where the
        pass reads a document's row beyond it (`whole_rows`): each slot whose document holds a real token not
        stopped (`document_any`), or where rows go whole, the real tokens not stopped as they lie, a row
        looping where any does (row 17665: each slot's document was found, by a scatter and a gather of every
        token, for a plan reading its row's alone)."""
        stopped = self.real & ~self.exited
        if self.whole_rows or self.heads is None:
            return repacked(stopped, None, self.cap, self.axes, self.trimmed)
        return repacked(document_any(stopped, self.heads), self.heads, self.cap, self.axes, self.trimmed)

    def passes[State](self, model, state: State, steps: range, *, run: Callable[..., State],
                      exiting: Callable[..., tuple[jax.Array, PassExit, jax.Array | None]],
                      compacting: Callable[[State], bool],
                      ran: Callable[[State], None] | None = None) -> tuple[State, jax.Array | None]:
        """The passes `steps` (from 0, the first pass's own exit read at 0), each traced alone, by the one
        schedule a stop runs them: each later pass run where some real token has not stopped (`ran_pass`),
        and after each pass the stop reads, its exit read (`read`). `state` is the passes' carry as the pass
        before `steps` left it, its last pass's publications among it; `run(module, state, *, step, rows,
        normed)` runs pass `step` over every row (`rows` None) or over the rows still looping (`rows` the
        batch rows that stopped), `normed` the normed output of the exit read after the pass before (None
        where none was, its step norm norming the state itself); `exiting(module, state, *, step)` is the exit
        of the pass that left `state`: the state a stop keeps of it, what the rule reads (`PassExit`) and its
        normed output (None where none); `ran(state)`, where given, follows each pass (a cached call's kept
        block cache, the publications it reads). The passes' carry as the last left it, and the normed output
        of the exit read after the last (None where none was)."""
        normed = None
        for step in steps:
            if step:
                state = self.ran_pass(model, state, step, run=run, compact=compacting(state), normed=normed)
                if ran is not None:
                    ran(state)
            normed = self.read(model, state, step, exiting=exiting) if self.reads(step) else None
        return state, normed

    def ran_pass[State](self, model, state: State, step, *, run: Callable[..., State], compact: bool,
                        normed) -> State:
        """Later pass `step` (static, or a scan's traced step), run only where some real token has not
        stopped, skipped where none (`sown_switch`), over the rows still looping alone where `compact`
        (`compacted`), planned within the pass it runs (`repacked`: a skipped pass plans none, row 17631),
        its batch rows counted (`widths`: each group's least halving holding its documents still looping
        where it compacts, the batch where not, none where skipped)."""
        def running(module, state: State) -> tuple[State, jax.Array]:
            plan = self.repacked() if compact else None
            width = self.real.shape[0] if plan is None else plan.width
            return run(module, state, step=step, rows=plan, normed=normed), jnp.asarray(width, jnp.int32)

        state, width = sown_switch((~self.done).astype(jnp.int32), (_held_pass, running), model, state)
        self.widths.append(width)
        return state

    def read(self, model, state, step, *, exiting: Callable, reading=True):
        """Read pass `step`'s exit (static, or a scan's traced step) where `reading` (a scan's flag of the
        passes the stop reads) and some real token has not stopped, the first the stop reads always: its rule
        (`RowStop.rule`) run on it, beside it, and the tokens it stops keeping its state; a skipped read
        stops none, its logit never exiting (`NEVER_EXITS`). Its normed output (zero where skipped)."""
        def ruled(module, state, logits, history):
            selected, read, normed = exiting(module, state, step=step)
            if not self.stop.slotted:
                return selected, read, normed, self.stop.rule((*history, read))
            if logits is None and read.logit is not None:
                logits = _unread_logits(read.logit, self.steps)
            earlier = tuple(PassExit(None, None if logits is None else logits[index])
                            for index in range(self.steps - 1))
            return selected, read, normed, self.stop.rule((*earlier, read))

        history = tuple(self.history)
        if self.kept is None:
            # The first exit the stop reads, which no stop skips: none of its tokens has stopped yet.
            selected, read, normed, now = ruled(model, state, self.logits, history)
            ran = True
        else:
            index = (~self.done & reading).astype(jnp.int32)
            # A skipped read's outputs zero (`sown_switch`): no token stopped, its logit set never to exit.
            selected, read, normed, now = sown_switch(index, (_unread, ruled), model, state, self.logits,
                                                      history)
            ran = index == 1
        if not self.stop.slotted:
            self.history.append(read._replace(logit=None if read.logit is None else jnp.where(
                ran, read.logit, NEVER_EXITS).astype(read.logit.dtype)))
        if read.logit is not None:
            if self.logits is None:
                self.logits = _unread_logits(read.logit, self.steps)
            self.logits = self.logits.at[step].set(
                jnp.where(ran, read.logit, NEVER_EXITS).astype(read.logit.dtype))
        newly = now & ~self.exited
        held = newly.reshape(*newly.shape, *(1,) * (selected.ndim - newly.ndim))
        self.kept = selected if self.kept is None else jnp.where(held, selected, self.kept)
        self.chosen = jnp.where(newly, step, self.chosen)
        self.exited = self.exited | now
        return normed

    def carry(self) -> tuple:
        """What a scan of the passes carries of the stop (`restored`): its tokens stopped, the pass each
        stopped at, the states they keep and the logits read."""
        return self.exited, self.chosen, self.kept, self.logits

    def restored(self, carry: tuple) -> None:
        self.exited, self.chosen, self.kept, self.logits = carry

    def stopped(self) -> Stopped:
        assert self.kept is not None, "a stop reads the exit of some pass before the last (`RowStop.after`)"
        # A pass's count alone, or a scan's of its passes at once.
        return Stopped(self.kept, self.exited, self.chosen,
                       jnp.concatenate([jnp.atleast_1d(width) for width in self.widths]))


def _unread_logits(logit: jax.Array, steps: int) -> jax.Array:
    """Every exit before a loop's last of `steps` unread (`NEVER_EXITS`), `[steps - 1, *logit.shape]`, placed
    as an exit's gate logit `logit` is."""
    placed = explicit_placement(jax.typeof(logit))
    out = None if placed is None else prefix_whole(placed)
    return placed_zeros((steps - 1, *logit.shape), logit.dtype, out, logit) + jnp.asarray(
        NEVER_EXITS, logit.dtype)


def every_token(x: jax.Array, rows: int = 0) -> jax.Array:
    """Every token of `x` real `[B, S]`, its rows and tokens its dimensions `rows` and `rows + 1`, placed as
    `x` places them: a whole mask beside rows an Explicit axis places would meet them in each operation."""
    index = tuple(slice(None) if axis in (rows, rows + 1) else 0 for axis in range(x.ndim))
    sliced = x[index]
    return ~placed_zeros(sliced.shape, bool, explicit_placement(jax.typeof(sliced)), sliced)


def _held_pass(module, carry):
    """A pass a stop skips (`Stopping.ran_pass`): its carry as it stands, its rows none (zero, as
    `sown_switch` shapes them)."""
    return carry, None


def _unread(module, state, logits, history):
    """An exit a stop skips (`Stopping.read`): nothing, its outputs zero as `sown_switch` shapes them."""
    return


def stopped_on(model, stopped: Stopped, last: jax.Array) -> jax.Array:
    """The state a call's stop hands on (`Stopping`): each stopped token's kept state, every other's `last`;
    each token's 1-based pass and each later pass's batch rows written where a caller opens `EXIT_PASSES`
    (`chosen`, `widths`), a write nothing reads otherwise."""
    model.sow(EXIT_PASSES, 'chosen', stopped.chosen + 1)
    model.sow(EXIT_PASSES, 'widths', stopped.widths)
    held = stopped.exited.reshape(*stopped.exited.shape, *(1,) * (last.ndim - stopped.exited.ndim))
    return jnp.where(held, stopped.kept, last)


def compactable(model, held, batch: int, length: int) -> bool:
    """Whether a stopping pass of `model`'s call may run over its rows still looping alone (`compacted`):
    where nothing the call writes beside its state holds a row of each (`_writes_exit_passes_alone`), and
    every row-holding array of `held` (the call's inputs, the publications a pass reads and leaves, a driven
    loop's carry) holds its `batch` rows' `length` tokens beside them (`_token_aligned`)."""
    return (model.scope is not None and _writes_exit_passes_alone(model.scope.mutable)
            and _token_aligned(held, batch, length))


def reads_rows(model, layers: tuple[int, int]) -> bool:
    """Whether a stopping pass over `model`'s block `layers` ([first, end)) runs each row holding a document
    still looping whole (`Stopping.whole_rows`): where a layer of it may compute a token from tokens of its
    row beyond its own document (`ReadsRows`: a capacity)."""
    return isinstance(model, ReadsRows) and model.reads_rows(layers)


def _writes_exit_passes_alone(mutable) -> bool:
    """Whether a call's mutable collections (Flax's filter, as its scope holds it) are none or the exit
    passes alone (`EXIT_PASSES`), which `stopped_on` sows once over every row after the passes: what no
    pass over fewer rows writes. Every other filter (all, a deny list, any other collection) may name one a
    pass writes a row of."""
    if mutable is False:
        return True
    names = (mutable,) if isinstance(mutable, str) else mutable
    return isinstance(names, list | tuple | set | frozenset) and set(names) <= {EXIT_PASSES}


def _token_aligned(tree, batch: int, length: int) -> bool:
    """Whether every array, JAX's or the host's, of `tree` (a call's inputs, the prelude's publications and
    the last pass's; a driven loop's carry) that holds the call's `batch` rows holds its `length` tokens
    beside them (`[B, S, ...]`), as `compacted` gathers and scatters them: a cross-attention's context
    `[B, C, D]`, its lengths `[B]`, a bias over heads `[B, H, S, S]` or a CSA2 layer's compressed entries
    `[B, S // rate, D]` holds the rows alone, and a pass reading or leaving one runs over every row. A
    selection the passes share (`Kept`) gathers by its queries, whatever holds it, and a first pass's rows of
    what its later passes read (`PassPublished`) along their rows, their second axis."""
    return all(_coordinates(leaf) or not isinstance(leaf, jax.Array | np.ndarray) or leaf.ndim == 0
               or leaf.shape[0] != batch or leaf.shape[:2] == (batch, length)
               for leaf in jax.tree.leaves(tree, is_leaf=lambda node: _coordinates(node) or isinstance(
                   node, Kept | PassPublished)))


def _coordinates(node) -> bool:
    """Whether `node` is a call's token coordinates (`dew.layout.Coordinates`), whose arrays are its rows'
    own (its tokens' fields `[B, S]`, its documents' `firsts` and forks' parents `[B, D]`, each numbered
    within its row) but for positions every row shares (`[S]`, `Coordinates.places`): `compacted` gathers
    them by row (`Repack.gathered_rows`)."""
    return isinstance(node, Coordinates)


def _buckets(batch: int) -> list[int]:
    """The batch's halvings a compacted pass runs over (`compacted`), `[B, B // 2, ..., 1]`."""
    sizes = [batch]
    while sizes[-1] > 1:
        sizes.append(sizes[-1] // 2)
    return sizes


def _bucket(sizes: Sequence[int], looping: jax.Array) -> jax.Array:
    """The index of the smallest of `sizes` (`_buckets`) that holds `looping` rows."""
    return jnp.sum(jnp.asarray(sizes) >= looping) - 1


def packs_documents(coordinates: Coordinates | None) -> bool:
    """Whether a call packs documents into its rows, each a stop's unit (`document_units`): several a row
    (`Coordinates.segments`, `max_segments`), each a contiguous run of its row's slots, none continuing
    another (`forks`) and no tail of targets past them (`finals`)."""
    return (coordinates is not None and coordinates.segments is not None and coordinates.max_segments > 1
            and coordinates.forks is None and coordinates.finals == 1)


def document_units(coordinates: Coordinates | None) -> tuple[jax.Array | None, int]:
    """The units a stop pools its tokens and compacts its passes by (`Stopping.heads`, `cap`): where the call
    packs documents into its rows (`packs_documents`), each slot's document's first slot `[B, S]`
    (`run_heads`) and the documents a row holds at most; else None and one, each row its one unit."""
    if not packs_documents(coordinates):
        return None, 1
    assert coordinates is not None and coordinates.segments is not None
    return run_heads(coordinates.segments), coordinates.max_segments


CROSSING = ('pairwise_mask', 'key_positions', 'key_runs')
"""The visibility a call's attention may be given in place of its documents' isolation (`AttentionMetadata`
fields, `CausalSelfAttention`'s masking): each lets a token read keys of any document of its row."""


def call_units(inputs: Mapping) -> tuple[jax.Array | None, jax.Array | None, int, jax.Array | None]:
    """A call's real tokens (`layout.real_slots`: those it marks valid less a packed row's padding, its
    documents' 0; None where every token is real), each slot's document by
    its first slot where it packs documents into its rows, the documents a row holds at most
    (`document_units`; None and one where each row is its one) and, where it pads its rows on the right
    (`Coordinates.right_padded`), its valid tokens, each document's first (`trimmed`, `_runs_begun`): what a
    row's exit gate pools over (`gate_logit`) and a stop compacts by (`Stopping`), derived once a
    call (`_Passes.units`). A call whose attention is given its visibility (`CROSSING`) keeps each row one
    unit: its documents may read one another, as moved apart they could not (row 17536's review)."""
    metadata = inputs.get('attention_metadata')
    if metadata is None:
        return None, None, 1, None
    laid = metadata.coordinates
    # A packed row's padding is real to no stop or pool, its documents' 0 alone where the call marks none
    # valid (a decision window's); no key mask is made of it.
    real = (metadata.valid if laid is None or laid.segments is None
            else real_slots({COORDINATES_FIELD: laid}, jnp.shape(laid.segments)))
    if any(getattr(metadata, name) is not None for name in CROSSING):
        return real, None, 1, None
    trimmed = laid.valid if laid is not None and laid.right_padded else None
    return real, *document_units(laid), trimmed


def run_heads(segments) -> jax.Array:
    """Each slot's first slot of the run of equal `segments` `[B, S]` that holds it: its document's, a padding
    run's own; whole along the slots where an Explicit axis splits them (a sequence axis, `whole_along`), a
    run's first slot on whichever device holds it (row 17681's witness: a split row's run was cut at it)."""
    segments = whole_along(jnp.asarray(segments), 1)
    slots = jnp.arange(segments.shape[1], dtype=jnp.int32)
    return jax.lax.cummax(jnp.where(_run_starts(segments), slots, 0), axis=1)


def document_any(values: jax.Array, heads: jax.Array | None) -> jax.Array:
    """Whether any slot of each slot's document holds `values` `[B, S]` (its run by its first slot, `heads`;
    None, its row): a row at a time (`jax.vmap`), its rows placed as they lie (row 17640: an index of every
    row read rows an Explicit axis splits as one), each row's slots whole where heads are (`run_heads`)."""
    if heads is None:
        return jnp.broadcast_to(jnp.any(values, axis=1, keepdims=True), values.shape)
    length = values.shape[1]

    def row(values, heads):
        held = jnp.zeros(length, bool).at[jnp.where(values, heads, length)].set(
            True, mode="drop", wrap_negative_indices=False)
        return _in_bounds(held, heads)

    with typed_mesh(values):
        return jax.vmap(row)(whole_along(values, 1), heads)


def document_mean(values: jax.Array, real: jax.Array, heads: jax.Array) -> jax.Array:
    """Each slot's document's mean `[..., B, S, D]` of `values` `[..., B, S, D]` over its real tokens (`real`
    `[B, S]`), each document's slots by their first (`heads`): a row's exit gate pooling each of its
    documents (`gate_logit`). Selected, not weighed: a padding token's state is unspecified, a NaN
    among them. A row at a time, as `document_any` reads them."""
    def row(values, real, heads):
        held = jnp.where(real[:, None], values, 0)
        sums = jnp.zeros_like(held).at[..., heads, :].add(
            held, mode="promise_in_bounds", wrap_negative_indices=False)
        counts = jnp.zeros(real.shape, values.dtype).at[heads].add(
            real.astype(values.dtype), mode="promise_in_bounds", wrap_negative_indices=False)
        return (_in_bounds(sums, (..., heads, slice(None)))
                / jnp.maximum(_in_bounds(counts, heads), 1)[:, None])

    rows = values.ndim - 3
    with typed_mesh(values):
        return jax.vmap(row, in_axes=(rows, 0, 0), out_axes=rows)(whole_along(values, rows + 1),
                                                                   whole_along(real, 1), heads)


def gate_logit(model, output: jax.Array, valid: jax.Array | None, heads: jax.Array | None) -> jax.Array:
    """The exit gate's logit `[..., B, S, 1]` of a pass's normed exit states `output` `[..., B, S, D]`:
    each token's (`Loop.exit_by='token'`), or one a document, the gate of the document's mean over its real
    tokens (`valid`, every token where None) broadcast over the document (`'row'`): a row's, or each of a
    packed row's documents' by its first slot (`heads`, `document_units`): the hazard the exit
    objective trains and a threshold reads, alike."""
    if model.loop.exit_by == "token":
        return model.early_exit_gate(output)
    # Over the tokens' axis, a scan's passes stacked before it alike.
    wide = at_least_fp32(output.dtype)
    if heads is not None:
        real = every_token(output, output.ndim - 3) if valid is None else valid.astype(bool)
        pooled = document_mean(output.astype(wide), real, heads)
        return model.early_exit_gate(pooled.astype(output.dtype))
    # Selected, not weighed: a padding token's state is unspecified (`AttentionMetadata.valid`), a NaN among
    # them, whose product with zero is NaN.
    real = (every_token(output, output.ndim - 3) if valid is None else valid.astype(bool))[..., None]
    pooled = jnp.sum(jnp.where(real, output.astype(wide), 0), axis=-2, keepdims=True) / jnp.maximum(
        jnp.sum(real, axis=-2, keepdims=True).astype(wide), 1)
    return jnp.broadcast_to(model.early_exit_gate(pooled.astype(output.dtype)), (*output.shape[:-1], 1))


def _stopping_mesh(array: jax.Array) -> jax.sharding.AbstractMesh:
    """The abstract mesh governing a stopping pass over `array`: the ambient mesh where set, else the
    Explicit mesh placing `array`'s type (so a meshless Explicit call resolves the same group axes)."""
    mesh = jax.sharding.get_abstract_mesh()
    if not mesh.empty:
        return mesh
    placed = explicit_placement(jax.typeof(array))
    return mesh if placed is None else placed.mesh.abstract_mesh


def group_axes(rows: jax.Array) -> tuple[str, ...]:
    """The mesh axes in context (or on `rows`'s typed Explicit mesh) that split a call's rows (the leading
    axis of `rows`, its stream or any array of its rows `[B, S, ...]`) into the groups a compacted pass
    repacks apart, each group one device's rows, so no document moves between devices: as the call lays its
    rows on the mesh (`rows_on_mesh`), the Explicit axes its type places them on (whatever axis it names,
    row 17632: a row axis no logical rule names left every document free to move between the devices) and
    the Auto axes the logical rules split the rows those leave a device over (row 17659: two rows an Explicit
    axis of two placed beside an Auto data axis of two, which the rows' whole count was split over, split
    unevenly, so neither grouped them); none where none splits them."""
    mesh = _stopping_mesh(rows)
    if mesh.empty:
        return ()
    with jax.sharding.use_abstract_mesh(mesh):
        return mesh_axes(rows_on_mesh(rows)[0])


class Repack(NamedTuple):
    """Where a compacted pass runs each document still looping (`repacked`), each at its own slots:
    `source` `[groups, rows, S]`, the row of its group each compacted row's slot reads (-1 where no document
    fills it); `placed` `[groups, rows, S]`, the compacted row each of its group's slots went to (-1 where its
    document has stopped); `used`, the most compacted rows a group fills; `heads`, each slot's document's
    first slot (`run_heads`; None, each row its one unit) and `cap`, the documents a source row holds at
    most."""

    source: jax.Array
    placed: jax.Array
    used: jax.Array
    heads: jax.Array | None
    cap: int
    fitted: jax.Array | int = 0
    """The index among `capacities` of the layout a compacted pass takes, the least holding its rows' runs."""

    @property
    def sizes(self) -> list[int]:
        """The compacted rows a group's pass may run, its rows' halvings (`_buckets`)."""
        return _buckets(self.source.shape[1])

    @property
    def bucket(self) -> jax.Array:
        """The index of the least of `sizes` holding every group's documents still looping."""
        return _bucket(self.sizes, self.used)

    def gathered_rows(self, values, size: int) -> jax.Array:
        """Where each compacted row is one source row whole (`heads` None, `_ranked`): `values` `[B, ...]`
        gathered into each group's first `size` compacted rows `[groups * size, ...]`, one group at a time
        over the plan's placement (`_placed_groups`), keeping every trailing axis's Explicit placement (such
        as a sequence split) intact: the one whole-row gather for activations, coordinates and blocks."""
        groups, rows, _ = self.source.shape
        array = jnp.asarray(values)
        if array.shape[0] == 1 and groups * rows > 1:
            array = jnp.broadcast_to(array, (groups * rows, *array.shape[1:]))
        grouped = _placed_groups(array.reshape(groups, rows, *array.shape[1:]), self.source)
        with typed_mesh(grouped):
            picked = jax.vmap(_in_bounds)(grouped, self.source[:, :size, 0])
        return picked.reshape(groups * size, *array.shape[1:])

    @property
    def capacities(self) -> tuple[int, ...]:
        """The runs a compacted pass's layout may bound its rows by (`Coordinates.max_segments`), the least
        holding its rows' runs taken (`fitted`): the most a compacted row holds, its group's every document
        and a run of no document's slots before, between and after them, no more than its slots; and where
        that passes the most a fused packed attention takes (`attention_kernels.FLASH_PACKED_SEGMENTS`), that
        too, so a pass whose rows hold no more runs takes it. An attention named FlashAttention
        (`generation.chosen`) takes that alone, its documents placed within it (`repacked`)."""
        rows, length = self.source.shape[1:]
        most = min(2 * rows * self.cap + 1, length)
        if most <= FLASH_PACKED_SEGMENTS:
            return (most,)
        return (FLASH_PACKED_SEGMENTS,) if _flash_named() else (FLASH_PACKED_SEGMENTS, most)

    @property
    def width(self) -> jax.Array:
        """The rows the compacted pass runs, every group's (`Stopping.count`)."""
        return self.source.shape[0] * _in_bounds(jnp.asarray(self.sizes), self.bucket)

    def gathered(self, values, size: int) -> jax.Array:
        """`values` `[B, S, ...]` as a compacted pass's `size` rows a group hold them, `[groups * size, S,
        ...]`: each slot its document's (a slot no document fills, its group's first row's), read from its
        rows whole along their slots (an Explicit sequence axis's split gathered, `whole_along`) and left
        whole: a metadata reader's runs, ranks and blocks read along them (`_runs_begun`, `_blocks_repacked`,
        `_coordinates_repacked`), and the pass's activations split again where it takes them
        (`compacted`'s, `_slots_as`; row 17681's witness)."""
        groups, rows, length = self.source.shape
        slots = jnp.arange(length)
        grouped = _placed_groups(jnp.asarray(values).reshape(groups, rows, length, *jnp.shape(values)[2:]),
                                 self.source)
        with typed_mesh(grouped):
            picked = jax.vmap(lambda held, source: _in_bounds(held, (jnp.maximum(source, 0), slots)))(
                whole_along(grouped, 2), self.source[:, :size])
        return picked.reshape(groups * size, length, *picked.shape[3:])

    def runs(self, trimmed: jax.Array | None) -> jax.Array:
        """The most runs a compacted row's layout holds (`_runs_begun`; `trimmed`, a right-padded call's valid
        tokens), every group's."""
        return jnp.max(jnp.sum(_runs_begun(self, self.source.shape[1], trimmed), axis=1))


def repacked(looping: jax.Array, heads: jax.Array | None, cap: int, axes: tuple[str, ...] = (),
             trimmed: jax.Array | None = None) -> Repack:
    """Where a compacted pass runs the documents of `looping`'s slots `[B, S]` (`Stopping.repacked`), each
    document by its first slot (`heads`), within each group of rows the mesh axes `axes` split them into
    (`group_axes`, a device's rows each, each group placed on its own device): each document keeps its own
    slots and goes to the first compacted row whose documents' slots it overlaps none of, the documents taken
    by their first slot (first fit over intervals by their start, as many rows as most documents overlap at
    one slot, however many a row then holds; where FlashAttention is named (`generation.chosen`), a row
    taking a document only where its runs as its coordinates lay them out stay within the 64 its packed
    sequences hold, `Repack.capacities`, so the pass runs the fewest rows that route takes). A document's
    slots kept, each layer reads it as in its own row: its positions, its windows' and chunks' alignment, its
    compressed blocks (row 17536: a row whose one document kept looping ran every pass over every document
    beside it). Where each row is its one unit (`heads` None), its rows still looping first, in their order
    (`_ranked`), no interval placed. `cap`, the documents a source row holds at most; `trimmed`, a
    right-padded call's valid tokens. The layout it takes
    is the least of `Repack.capacities` holding its rows' runs as their coordinates lay them out
    (`_runs_begun`): where none does (a named FlashAttention's whose source rows' runs alone pass it), every
    row runs as it is."""
    batch, length = looping.shape
    mesh = _stopping_mesh(looping)
    groups = math.prod(mesh.shape[axis] for axis in axes)
    rows = batch // groups
    if heads is None:
        return _ranked(looping, groups, cap)
    budget = FLASH_PACKED_SEGMENTS if _flash_named() else None
    real = jnp.ones((batch, length), bool) if trimmed is None else jnp.asarray(trimmed, bool)

    def group(looping: jax.Array, heads: jax.Array, real: jax.Array):
        # Made within the group's own program: a map over Explicit axes takes no array it closes over.
        slots = jnp.arange(length, dtype=jnp.int32)
        owner = jnp.broadcast_to(jnp.arange(rows, dtype=jnp.int32)[:, None], (rows, length))
        begins = heads == slots
        # Each document's end: the next one's first slot in its row, past its last slot where none follows;
        # and past its last real slot, where its runs end (`_runs_begun`).
        following = jax.lax.cummin(jnp.where(begins, slots, length), axis=1, reverse=True)
        ends = jnp.concatenate([following[:, 1:], jnp.full((rows, 1), length, jnp.int32)], axis=1)
        lasts = jnp.zeros((rows, length), jnp.int32).at[owner, heads].max(
            jnp.where(real, slots + 1, 0), mode="promise_in_bounds", wrap_negative_indices=False)
        starting = begins & looping
        # The documents to place, each by its first slot, then its row.
        order = jnp.sort(jnp.where(starting, slots * rows + owner, length * rows).ravel())

        def place(index, carry):
            row_end, real_end, runs, target = carry
            chosen = _in_bounds(order, index)
            divisor = jnp.int32(rows)
            first, row = jax.lax.div(chosen, divisor), jax.lax.rem(chosen, divisor)
            last = jnp.maximum(_in_bounds(lasts, (row, first)), first + 1)
            # A row fits a document past its end; under a budget, where its runs, the document's and a run of
            # no document's slots before it and after it, stay within it. A document's own row always fits
            # it where no budget binds: its rows are a packing of its group's documents.
            gap = (first > real_end).astype(jnp.int32)
            fits = row_end <= first
            if budget is not None:
                fits = fits & (runs + 1 + gap + (last < length) <= budget)
            at = jnp.argmax(fits)
            fit = _in_bounds(fits, at)
            return (row_end.at[at].set(
                        jnp.where(fit, _in_bounds(ends, (row, first)), _in_bounds(row_end, at)),
                        mode="promise_in_bounds", wrap_negative_indices=False),
                    real_end.at[at].set(
                        jnp.where(fit, last, _in_bounds(real_end, at)),
                        mode="promise_in_bounds", wrap_negative_indices=False),
                    runs.at[at].add(
                        jnp.where(fit, 1 + _in_bounds(gap, at), 0),
                        mode="promise_in_bounds", wrap_negative_indices=False),
                    target.at[row, first].set(
                        jnp.where(fit, at, -1),
                        mode="promise_in_bounds", wrap_negative_indices=False))

        held = (jnp.zeros(rows, jnp.int32), jnp.zeros(rows, jnp.int32), jnp.zeros(rows, jnp.int32),
                jnp.full((rows, length), -1, jnp.int32))
        row_end, _, _, target = jax.lax.fori_loop(0, jnp.sum(starting), place, held)
        placed = jnp.where(looping, _in_bounds(target, (owner, heads)), -1)
        source = jnp.full((rows, length), -1, jnp.int32).at[jnp.where(placed >= 0, placed, rows), slots].set(
            owner, mode="drop", wrap_negative_indices=False)
        # A document no row took leaves every row to run as it is.
        missed = jnp.any(looping & (placed < 0))
        return source, placed, jnp.where(missed, rows, jnp.sum(row_end > 0))

    def placing(*operands: jax.Array):
        # A device's rows `[B / groups, S]` (every row, off a mesh), its groups' each.
        return jax.vmap(group)(*(each.reshape(-1, rows, length) for each in operands))

    operands = (looping, heads, real)
    if groups > 1:
        # Each group placed on its own device (`group_axes`): a loop over its documents of its own count, no
        # device waiting on another's. An operand an Explicit axis places otherwise is placed as the map takes
        # it (`placed_for_map`: a row's every slot real, typed whole).
        spec = jax.sharding.PartitionSpec(axes)
        placing = jax.shard_map(placing, in_specs=(spec,) * 3, out_specs=(spec,) * 3, axis_names=set(axes),
                                check_vma=False)
        # Each row's metadata whole along its slots, which the plan sorts a row at a time: an Explicit axis
        # splitting them (a sequence axis) gathered, the map holding its groups' rows alone (row 17681: the
        # slot axis it left split was flattened into the rows it sorted).
        auto = frozenset(mesh.auto_axes)
        whole = kept_axes(jax.sharding.PartitionSpec(axes, None), lambda axis: axis not in auto)
        with jax.sharding.use_abstract_mesh(mesh):
            operands = placed_for_map((spec,) * 3, resharded_as(whole, operands), axes)
            source, placed, used = placing(*operands)
    else:
        source, placed, used = placing(*operands)
    plan = Repack(source, placed, jnp.max(used), heads, cap)
    capacities = plan.capacities
    fitted = jnp.sum(jnp.asarray(capacities) < plan.runs(trimmed))
    held = fitted < len(capacities)
    return plan._replace(used=jnp.where(held, plan.used, rows), fitted=jnp.where(held, fitted, 0))


def _flash_named() -> bool:
    """Whether the attention a call's block takes is FlashAttention by name (`generation.chosen`), which
    holds a packed row's runs to its bound (`attention_kernels.FLASH_PACKED_SEGMENTS`)."""
    return generation.kernel_named(generation.Choice.ATTENTION) in (FLASH.name, FLASH_INFERENCE.name)


def _ranked(looping: jax.Array, groups: int, cap: int) -> Repack:
    """`repacked` of rows each its one unit: each group's rows still looping first, in their order, each
    compacted row one of them whole."""
    batch, length = looping.shape
    rows = batch // groups
    live = jnp.any(looping, axis=1).reshape(groups, rows)
    order = jnp.argsort(~live, axis=1, stable=True).astype(jnp.int32)
    rank = jnp.argsort(order, axis=1).astype(jnp.int32)
    source = jnp.broadcast_to(order[..., None], (groups, rows, length))
    placed = jnp.broadcast_to(jnp.where(live, rank, -1)[..., None], (groups, rows, length))
    return Repack(source, placed, jnp.max(jnp.sum(live, axis=1)), None, cap)


def _offsets_rowwise(move: Callable, *held: SpanOffsets) -> SpanOffsets:
    """A compacted pass's span offsets (`compacted`), each part of `held` (one, or the full and the
    compacted's) moved along its rows by `move(*parts, axis)`: an offset's at axis 1, the transition's weights
    at the axis their caller reads (`axis` None), a part one of them lacks none."""
    def part(parts: list, axis: int | None):
        return None if any(each is None for each in parts) else move(*parts, axis)

    return SpanOffsets(move(*(each.entered for each in held), 1),
                       move(*(each.endpoints for each in held), 1), (),
                       part([each.gain for each in held], 1), part([each.shift for each in held], 1),
                       part([each.transition for each in held], 1),
                       part([each.transition_weights for each in held], None))


def _bank_rowwise(move: Callable, *held: MemoryBank, point_axis: int) -> MemoryBank:
    """A compacted pass's memory bank (`compacted`), each part of `held` moved along its rows by `move(*parts,
    axis)`: its lanes, pending total, writes and trajectory at axis 1, its point (offsets, `_offsets_rowwise`,
    or an array at `point_axis`) as it is held, a part one of them lacks none."""
    def part(parts: list):
        return None if any(each is None for each in parts) else move(*parts, 1)

    points = [each.point for each in held]
    offsets = [each for each in points if isinstance(each, SpanOffsets)]
    point = _offsets_rowwise(move, *offsets) if len(offsets) == len(points) else move(*points, point_axis)
    writes = (None if any(each.writes is None for each in held)
              else tuple(move(*parts, 1) for parts in zip(*(each.writes for each in held), strict=True)))
    return MemoryBank(point, move(*(each.lanes for each in held), 1), part([each.pending for each in held]),
                      writes, part([each.trajectory for each in held]))

def _rowwise(move: Callable, axis_of: Callable, *held):
    """`held`, a compacted pass's offsets (`SpanOffsets`, `_offsets_rowwise`) or its memory banks
    (`MemoryBank`, `_bank_rowwise`, its point along the axis `axis_of` finds its rows on), each part moved
    along its rows by `move(*parts, axis)`; None where they are neither."""
    if all(isinstance(each, SpanOffsets) for each in held):
        return _offsets_rowwise(move, *held)
    if all(isinstance(each, MemoryBank) for each in held):
        return _bank_rowwise(move, *held, point_axis=0 if axis_of(held[0].point) == 0 else 1)
    return None


def _row_axis(leaf, rows: tuple[int, int]) -> int | None:
    """The axis a compacted pass moves `leaf` along (`compacted`): a row's array's, whose leading axes are
    the call's `rows` and tokens (a state, its bank, an input, a mask, a publication), 0; None for a table
    of the tokens' (a position's rotation), whatever its sizes, and anything else."""
    if not isinstance(leaf, jax.Array | np.ndarray):
        return None
    return 0 if leaf.shape[:2] == rows else None


def _taken_whole(node) -> bool:
    """Whether a compacted pass moves `node` along its rows whole (`compacted`): the call's coordinates, a
    selection, a first pass's rows of what its later passes read, a memory bank, offsets, or what numbers
    its blocks."""
    return (_coordinates(node) or isinstance(node, (Kept, PassPublished, MemoryBank, SpanOffsets))
            or _numbers_blocks(node))


def compacted(ran: Callable, module, carry, operands, plan: Repack, length: int, whole=None):
    """`ran(module, carry, operands)`'s pass over the documents of `carry` still looping (`plan`, `repacked`:
    each at its own slots, repacked into the fewest rows of its group, a device's), gathered into each
    group's least halving of its rows that holds them (`Repack.sizes`, one program a size under
    `lax.switch`), with every array of `operands` whose leading axes are the call's rows and its `length`
    tokens (its inputs, the publications the pass reads, the block's input, the step norm's input), and
    scattered back slot by slot: a pass over fewer rows computes fewer, a document that stopped none (rows
    12927, 17536). `ran` returns the pass's carry and what the pass leaves beside it (its publications), each
    slot's scattered into `whole` (the last pass's) where given. The call's coordinates gather as each
    compacted row holds its documents (`_coordinates_repacked`), a block router's blocks numbered along it
    again (`_blocks_repacked`). A slot no document fills, and a row in the
    bucket beside them, runs the pass too, its state no output reads. A call holding a row-holding array
    beside them runs its passes over every row (`compactable`). A selection the passes share gathers by its
    queries (`Kept.gathered`). A messaged loop's memory lanes and pending
    total (`MemoryBank`) gather and scatter by their rows and tokens, their second and third axes."""
    groups, rows, _ = plan.source.shape
    batch = groups * rows
    axis_of = functools.partial(_row_axis, rows=(batch, length))
    scattered = functools.partial(_scattered, plan, length=length)

    def gathered(leaf, size: int, axis: int = 0) -> jax.Array:
        # An activation of the compacted rows, split along their slots as the call's are (`_slots_as`).
        moved = jnp.moveaxis(jnp.asarray(leaf), (axis, axis + 1), (0, 1))
        taken = (plan.gathered_rows(moved, size) if plan.heads is None
                 else _slots_as(plan.gathered(moved, size), moved))
        return jnp.moveaxis(taken, (0, 1), (axis, axis + 1))

    def taken(tree, size: int, capacity: int | None):
        held = [leaf for leaf in jax.tree.leaves(tree, is_leaf=_coordinates) if _coordinates(leaf)]
        published = any(isinstance(leaf, PassPublished) for leaf in jax.tree.leaves(tree, is_leaf=_taken_whole))
        segments = _coordinates_repacked(held[0], plan, size, capacity).segments if held and published else None

        def take(leaf, axis: int | None):
            # A part along its rows; the transition's weights where they have any (`axis` None).
            if axis is None:
                return leaf if axis_of(leaf) is None else gathered(leaf, size)
            return gathered(leaf, size, axis)

        def row_of(leaf):
            if _coordinates(leaf):
                return _coordinates_repacked(leaf, plan, size, capacity)
            if isinstance(leaf, Kept):
                return leaf.gathered(lambda queries: gathered(queries, size))
            if isinstance(leaf, PassPublished):
                return _rows_taken(leaf.by_rows(lambda each: gathered(each, size, 1), batch), segments)
            if (moved := _rowwise(take, axis_of, leaf)) is not None:
                return moved
            if _numbers_blocks(leaf):
                held = taken(dataclasses.replace(leaf, blocks=None), size, capacity)
                return dataclasses.replace(held, blocks=_blocks_repacked(leaf.blocks, plan, size))
            return leaf if axis_of(leaf) is None else gathered(leaf, size)
        return jax.tree.map(row_of, tree, is_leaf=_taken_whole)

    def put(full_tree, part, size: int):
        def put_back(full, each, axis: int | None):
            # A part along its rows; the transition's weights where they have any (`axis` None).
            if axis is None:
                return each if axis_of(full) is None else scattered(full, each, size)
            return scattered(full, each, size, axis)

        def placed(full, each):
            if (moved := _rowwise(put_back, axis_of, full, each)) is not None:
                return moved
            # A selection, and a first pass's rows its later passes read, stay the first pass's, which no
            # later one makes anew.
            if isinstance(full, Kept | PassPublished):
                return full
            return each if axis_of(full) is None else scattered(full, each, size)
        return jax.tree.map(placed, full_tree, part, is_leaf=lambda node: isinstance(
            node, (Kept, PassPublished, MemoryBank, SpanOffsets)))

    def bucket(size: int, capacity: int | None):
        def run(module, carry):
            state, left = ran(module, taken(carry, size, capacity), taken(operands, size, capacity))
            return put(carry, state, size), left if whole is None else put(whole, left, size)
        return run

    def every(module, carry):
        # Every row as it is where no fewer hold the documents still looping: no repacking, a stopped
        # document's state no output reads (`Stopping.kept`).
        return ran(module, carry, operands)

    # A program a size and, where its rows hold documents, a layout's capacity (`Repack.fitted`).
    capacities = (None,) if plan.heads is None else plan.capacities
    branches, offsets = [], []
    for size in plan.sizes:
        offsets.append(len(branches))
        branches += [every] if size == rows else [bucket(size, held) for held in capacities]
    kept = _in_bounds(jnp.asarray([size == rows for size in plan.sizes]), plan.bucket)
    index = _in_bounds(jnp.asarray(offsets), plan.bucket) + jnp.where(kept, 0, plan.fitted)
    return sown_switch(index, tuple(branches), module, carry)


def _grouped(plan: Repack, leaf, axis: int, held: int, length: int) -> jax.Array:
    """`leaf`'s rows and slots along `axis` grouped as `plan` places them, `held` rows a group
    (`compacted`)."""
    moved = jnp.moveaxis(jnp.asarray(leaf), (axis, axis + 1), (0, 1))
    return _placed_groups(moved.reshape(plan.source.shape[0], held, length, *moved.shape[2:]), plan.placed)


def _scattered(plan: Repack, full, part, size: int, axis: int = 0, *, length: int) -> jax.Array:
    """A compacted pass's `part` (`size` rows a group) scattered back into the call's every row (`full`),
    slot by slot along its rows' `axis` (`compacted`): a row a compacted row's where its rows hold whole
    ones (`Repack.heads` None), else each slot its compacted row's as `Repack.gathered` read it."""
    rows = plan.source.shape[1]

    def ungrouped(leaf) -> jax.Array:
        return jnp.moveaxis(leaf.reshape(-1, length, *leaf.shape[3:]), (0, 1), (axis, axis + 1))

    if plan.heads is None:
        def back_rows(held, ran, placed):
            took = _in_bounds(ran, jnp.maximum(placed, 0))
            return jnp.where((placed >= 0).reshape(*placed.shape, *(1,) * (held.ndim - 1)), took, held)

        with typed_mesh(plan.placed):
            return ungrouped(jax.vmap(back_rows)(
                _grouped(plan, full, axis, rows, length), _grouped(plan, part, axis, size, length),
                plan.placed[:, :, 0]))
    slots = jnp.arange(length)

    def back(held, ran, placed):
        took = _in_bounds(ran, (jnp.maximum(placed, 0), slots))
        return jnp.where((placed >= 0).reshape(*placed.shape, *(1,) * (held.ndim - 2)), took, held)

    # A compacted row's slot read from its rows whole along their slots, as `Repack.gathered` reads them.
    ran = whole_along(_grouped(plan, part, axis, size, length), 2)
    with typed_mesh(plan.placed):
        return ungrouped(jax.vmap(back)(_grouped(plan, full, axis, rows, length), ran, plan.placed))


def _rows_taken(moved: PassPublished, segments) -> PassPublished:
    """A first pass's rows of what its later passes read (`PassPublished`), `moved` into a compacted pass's
    rows (`compacted`), each key's document the compacted rows' own (`segments`, `_coordinates_repacked`'s),
    as each slot holds the same token's key."""
    def documented(held, layers: int):
        if not isinstance(held, PassKV) or held.documents is None or segments is None:
            return held
        return held._replace(documents=jnp.broadcast_to(segments, (layers, *segments.shape)))
    return PassPublished(tuple(
        (indices, jax.tree.map(functools.partial(documented, layers=len(indices)), held,
                               is_leaf=lambda node: isinstance(node, PassKV)))
        for indices, held in moved.pieces))


def _runs_begun(plan: Repack, size: int, trimmed: jax.Array | None) -> jax.Array:
    """Where each run of a compacted pass's `size` rows a group begins `[groups * size, S]`
    (`_coordinates_repacked`): a document's own, a run of no document's slots, and a right-padded call's
    padding (`trimmed` its valid tokens), each document's tokens past its real ones, run with those beside
    it, read by no real token."""
    groups = plan.source.shape[0]
    assert plan.heads is not None
    gathered = functools.partial(plan.gathered, size=size)
    held = (plan.source[:, :size] >= 0).reshape(groups * size, -1)
    batch, length = plan.heads.shape
    owner = jnp.broadcast_to(jnp.arange(batch, dtype=jnp.int32)[:, None], (batch, length))
    real = held if trimmed is None else held & gathered(jnp.asarray(trimmed, bool))
    # Each slot's document by its row and first slot, a hole's -1: a run begins where it changes.
    return _run_starts(jnp.where(real, gathered(owner) * length + gathered(plan.heads), -1))


def _slots_as(rows: jax.Array, like: jax.Array) -> jax.Array:
    """`rows` `[R, S, ...]`, whole along their slots (`Repack.gathered`), split along them as `like`'s
    `[B, S, ...]` are where an Explicit axis splits them (a sequence axis), every other dimension as it lies:
    a compacted pass's activations laid out as the call's."""
    held, own = explicit_placement(jax.typeof(like)), explicit_placement(jax.typeof(rows))
    if held is None or own is None:
        return rows
    split = spec_partitions(held.spec, 2)[1]
    if split is None:
        return rows
    entries = spec_partitions(own.spec, rows.ndim)
    return jax.sharding.reshard(
        rows, NamedSharding(own.mesh, with_partitions(own.spec, (entries[0], split, *entries[2:]))))


def _in_bounds(array: jax.Array, index) -> jax.Array:
    """Read `array[index]` with guaranteed nonnegative in-bounds indices, suppressing JAX's default
    signed-index wraparound (`wrap_negative_indices=False`, row 18030)."""
    return array.at[index].get(mode="promise_in_bounds", wrap_negative_indices=False)


def _placed_groups(grouped: jax.Array, like: jax.Array) -> jax.Array:
    """`grouped` `[groups, ...]` with its groups placed as `like`'s are where an Explicit axis splits `like`'s
    (a compacted pass's plan, `Repack`), each other dimension where it lies: an array of every row whole (a
    row index) read beside the plan's split groups, in one vmap over them; as it is otherwise."""
    target, held = explicit_placement(jax.typeof(like)), explicit_placement(jax.typeof(grouped))
    if target is None or held is None:
        return grouped
    lead = spec_partitions(target.spec, 1)[0]
    own = spec_partitions(held.spec, grouped.ndim)
    if mesh_axes(own[0]) == mesh_axes(lead):
        return grouped
    return jax.sharding.reshard(
        grouped, NamedSharding(target.mesh, with_partitions(held.spec, (lead, *own[1:]))))


def _numbers_blocks(node) -> bool:
    """Whether `node` is a call's metadata numbering a block router's blocks (`AttentionMetadata.blocks`),
    each row's from 0: `compacted` numbers them again along its rows (`_blocks_repacked`)."""
    return isinstance(node, AttentionMetadata) and node.blocks is not None


def _blocks_repacked(blocks: jax.Array, plan: Repack, size: int) -> jax.Array:
    """A block router's blocks `[B, S]` (`AttentionMetadata.blocks`, `dew.nn.inputs.numbered_blocks`: each
    row's numbered from 0, its padding -1) over a compacted pass's `size` rows a group `[groups * size, S]`
    (`compacted`): each compacted row's numbered from 0 again, one number for each source row's block it
    holds, wherever its slots lie, so a document routes its blocks as in its own row (row 17629: two rows'
    documents in one, their blocks numbered alike, chose their experts as one block; and its review: a block
    across a document's hole of padding, numbered as two runs, chose its experts as two); a slot no document
    fills, and its source row's padding, -1, a block of none (`dew.nn.moe.Router.block_mask`). Where each
    compacted row is one source row whole (`Repack.heads` None, `_ranked`), its blocks as that row numbered
    them (row 17661: numbered again, by a sort of every row's slots, to the same numbers)."""
    groups, rows, length = plan.source.shape
    batch = groups * rows
    if plan.heads is None:
        # Each compacted row is one source row whole (`Repack.gathered_rows`): `plan.source` holds a
        # nonnegative permutation, so no slot is missing.
        return plan.gathered_rows(jnp.broadcast_to(blocks, (batch, length)), size)
    held = (plan.source[:, :size] >= 0).reshape(groups * size, length)
    source = plan.gathered(jnp.broadcast_to(blocks, (batch, length)), size)
    owner = jnp.broadcast_to(jnp.arange(batch, dtype=jnp.int32)[:, None], (batch, length))
    return _ranked_keys(jnp.where(held & (source >= 0), plan.gathered(owner, size) * length + source, -1))


def _ranked_keys(keys: jax.Array) -> jax.Array:
    """Each slot's key's rank among the distinct keys of its row `[R, S]` (non-negative, -1 none), from 0 in
    their order, wherever along the row each key's slots lie; -1 where none."""
    order = jnp.argsort(keys, axis=1)
    # A row at a time, its rows placed as they lie (row 17640).
    with typed_mesh(keys):
        ordered = jax.vmap(_in_bounds)(keys, order)
    ranks = jnp.cumsum(_run_starts(ordered) & (ordered >= 0), axis=1, dtype=jnp.int32) - 1
    with typed_mesh(keys):
        numbered = jax.vmap(
            lambda order, ranks: jnp.zeros_like(ranks).at[order].set(
                ranks, unique_indices=True, mode="promise_in_bounds", wrap_negative_indices=False)
        )(order, ranks)
    return jnp.where(keys >= 0, numbered, -1)


def _run_starts(values: jax.Array) -> jax.Array:
    """Where each run of equal `values` `[R, S]` begins along its row: its first slot, and each slot whose
    value differs from the slot's before."""
    return jnp.concatenate([jnp.ones_like(values[:, :1], bool), values[:, 1:] != values[:, :-1]], axis=1)


def _coordinates_repacked(coordinates: Coordinates, plan: Repack, size: int, capacity: int | None
                          ) -> Coordinates:
    """`coordinates` of a compacted pass's `size` rows a group (`compacted`): each row its one unit, its
    row's gathered (`Repack.gathered_rows`); documents repacked, each compacted row's own at its slots, and
    each run of no document's slots a document of its own, isolated as a packed row's padding is, so a call
    the caller marked no tokens of runs as packed rows run (no mask of the valid tokens: a fused packed
    attention takes them, row 17536's review); a right-padded call's (`Coordinates.right_padded`) padding,
    each document's tokens past its real ones, isolated with them, its valid tokens so marked by none either,
    and any other call's marked as it marked them (`_runs_begun`). Its documents numbered by one builder
    (`dew.layout.coordinates`) to `capacity` (`Repack.capacities`); positions every row shares (`[S]`)
    kept by slot, a row's gathered."""
    if plan.heads is None:
        return jax.tree.map(lambda array: plan.gathered_rows(array, size) if jnp.ndim(array) >= 2 else array,
                            coordinates)
    groups = plan.source.shape[0]
    padded = coordinates.right_padded and coordinates.valid is not None
    begun = _runs_begun(plan, size, coordinates.valid if padded else None)
    held = (plan.source[:, :size] >= 0).reshape(groups * size, -1)
    # A right-padded call's valid tokens marked by none, its padding run apart; any other's as it marks them.
    valid = (None if coordinates.valid is None or padded
             else plan.gathered(jnp.asarray(coordinates.valid, bool), size) | ~held)
    positions = coordinates.positions
    if positions is not None and jnp.ndim(positions) > 1:
        positions = jnp.where(held, plan.gathered(positions, size), 0)
    assert capacity is not None
    return built_coordinates(segments=jnp.cumsum(begun, axis=1), valid=valid, positions=positions,
                             max_segments=capacity)

def sown_switch(index, branches, module, *operands, differentiated: bool = True):
    """`nn.switch` over Flax module functions whose last branch, a pass, sows what the others do not (its
    attention's statistics, its routers' loads, captures: what a pass writes beside its state): each other
    branch's collections take the pass's shape, its own entries kept and what it does not sow zero, so
    the branches agree, as `lax.switch` asks (`_shaped_like`); a branch returning None, whole or in a part of
    its outputs, returns the last's outputs there, zero, of the shapes the last branch traced to. A skipped
    pass's sows are zero; a reader weighs them by the count it gave (`looping.run_loop`'s `passes`). Each
    branch draws from the call's streams as it would in the
    switch's place (`_Draws`): a held pass's dropout masks are the ones its run would draw, the masks of a
    loop that runs every pass; draws after the switch come after the furthest branch's."""
    count = len(branches)

    def transform(*parts):
        functions, (scope, index, *operands) = parts[:count], parts[count:]
        draws = _Draws(scope)

        def inner(scope_fn, repack_fn, variable_groups, rng_groups):
            def branch(function, *operands):
                draws.restart()
                scope = scope_fn(variable_groups, rng_groups)
                ran = function(scope, *operands), repack_fn(scope)
                draws.reached()
                return ran

            pure = [functools.partial(branch, function) for function in functions]
            shaped, sown = eval_avals(pure[-1], *operands)

            def agreeing(function):
                def run(*operands):
                    out, variables = function(*operands)
                    # Where the branch returns None, the pass's outputs there zero (a None of the pass's own
                    # outputs, an empty tree, stays one).
                    filled = jax.tree.map(
                        lambda held, shape: jax.tree.map(zero_like, shape) if held is None else held, out,
                        shaped, is_leaf=lambda held: held is None)
                    return filled, _shaped_like(variables, sown)
                return run

            agreed = [agreeing(function) for function in pure]
            from ..host_memory import host_switch, on_host
            from .spanned import offloads

            switched = (host_switch(index, agreed, *operands)
                        if differentiated and (offloads(module) or on_host(operands))
                        else jax.lax.switch(index, agreed, *operands))
            draws.furthest()
            return switched

        return lift.pack(inner, (True,), (True,), (True,), name='switch')(scope)

    return lift_direct_transform(transform, tuple(branches), module, index, *operands)


class _Draws:
    """The draws from a call's streams of the scopes a switch lifts (`Scope.rng_counters`: Flax counts each
    scope's draws by stream in a tree beside its children's, which every scope it lifts shares), so each
    branch draws as it would alone: Flax traces a switch's branches one after another on one count, each
    branch's draws past the last's, a pass's dropout masks then whichever branch the switch traced it in."""

    def __init__(self, scopes):
        self.trees = [scope.rng_counters for scope in jax.tree.leaves(scopes)]
        self.start = [flatten_dict(tree) for tree in self.trees]
        self.ends: list[list[dict]] = []

    def restart(self):
        """Each count as it stood before the switch, for a branch about to trace."""
        for tree, counts in zip(self.trees, self.start, strict=True):
            _recounted(tree, counts)

    def reached(self):
        """Note where the branch just traced left each count."""
        self.ends.append([flatten_dict(tree) for tree in self.trees])

    def furthest(self):
        """Each count past every branch's draws, so no draw after the switch repeats one of a branch's."""
        for at, tree in enumerate(self.trees):
            ends = [end[at] for end in self.ends]
            _recounted(tree, {path: max(end.get(path, 0) for end in ends) for path in set().union(*ends)})


def _recounted(tree: dict, counts: dict):
    """`tree` (a scope's draw counts, `_Draws`) set in place to `counts` (by path), each count it lacks
    zero (a child scope a branch first made, which Flax counts from zero), so every live scope sharing the
    tree reads them."""
    for path in flatten_dict(tree).keys() | counts.keys():
        *parents, stream = path
        held = tree
        for parent in parents:
            held = held.setdefault(parent, {})
        held[stream] = counts.get(path, 0)


def _shaped_like(value, shape):
    """`value` (a branch's collections) in `shape`'s tree (the pass's, `jax.eval_shape`'s): each entry
    `value` holds at a place of `shape` kept, each it lacks zeros of its shape; each container rebuilt as
    `shape`'s own type (a `FrozenDict`, a `dict`, a tuple of sows), so the branches' trees agree. A sown
    value that is a structure of its own (a walk's `MemoryBank`) is an entry whole."""
    rebuilt: Callable[..., object] = type(shape)
    if isinstance(shape, Mapping):
        held = value if isinstance(value, Mapping) else {}
        return rebuilt({key: _shaped_like(held.get(key), each) for key, each in shape.items()})
    if type(shape) in (tuple, list):
        held = value if isinstance(value, (tuple, list)) else ()
        return rebuilt([_shaped_like(held[index] if index < len(held) else None, each)
                        for index, each in enumerate(shape)])
    if shape is None:
        return None
    if value is not None:
        return value
    # Any other node (a boxed variable's partitioning, `nn.LogicallyPartitioned`) by its leaves.
    return jax.tree.map(zero_like, shape)


def _output_spec(aval):
    """Keep Explicit sharding on mixed Auto/Explicit meshes and variation over Manual axes."""
    from jax.core import ShapedArray

    if isinstance(aval, ShapedArray):
        return jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=aval.sharding, manual_axis_type=aval.mat)
    return aval


def eval_avals(fn: Callable, *args):
    """The abstract output tree of `fn(*args)` with its full placement."""
    closed, out_shape = jax.make_jaxpr(fn, return_shape=True)(*args)
    return jax.tree.unflatten(jax.tree.structure(out_shape), map(_output_spec, closed.out_avals))


def converted_with_avals(fn: Callable, *args):
    """Return JAX's closure conversion and the output specs from that same trace."""
    outputs: list = []

    def traced(*operands):
        values = fn(*operands)
        outputs.append(jax.tree.map(lambda value: _output_spec(jax.typeof(value)), values))
        return values

    converted, hoisted = jax.closure_convert(traced, *args)
    return converted, hoisted, outputs[0]


def traced_once(stepped: Callable, *, exit_stop: bool, enter_stop: bool, exits: bool) -> Callable:
    """A loop's later pass (`stepped`, its scan's body: `looping._Passes.stepped`) as a Flax module function
    `(module, carry, theta, operands, step)`, each call of which runs one nested program (`dew.nn.nested`, a
    jit within the step's trace) traced once for every call of the same form, as Flax's lifted jit runs a
    module's function: the module's collections, the carry, θ, the operands every pass reads (the block's
    per-layer inputs, the prelude's publications, its injected input) and its step (its routers' rows,
    `Loop.router_weights`) its arguments, so the program holds no value of the trace around it and each
    pass's call reuses the first's trace. Its exit and its entry stopped where `exit_stop` and `enter_stop`
    say, statically, so a reverse pass prunes what the stops cut off (`_Passes.once`: a cut's, row 2696). A
    pass draws no randomness here
    (`_Passes.fixed`: a step whose block draws from any stream keeps the scan, one rounding its quantized
    gradients stochastically traces its passes apart), so the program takes no PRNG."""
    held: dict[str, Callable] = {}

    def program(variable_groups, carry, theta, operands, step):
        scope = held["scope"](variable_groups, ())
        # Isolate `rng_counters` so pushing child scopes with `rngs=()` never poisons outer scopes' counter
        # trees with streamless child dicts when later calls outside `traced_once` carry RNG streams.
        scope = jax.tree.map(lambda s: s.rewound(rewind_rngs=True), scope)
        return held["pass"](scope, carry, theta, operands, step), held["repack"](scope)

    # Its equations inlined where each call binds them, from the one trace: the step's program is the passes'
    # straight run, as XLA compiles it once a pass, where calls of one program each partitioned at their
    # boundary compiled slower than the passes traced apart.
    traced = nested(program, inline=True)

    def one_pass(module, carry, theta, operands, step):
        return stepped(module, carry, theta, step=step, exit_stop=exit_stop, enter_stop=enter_stop,
                       operands=operands, exits=exits)[:2]

    def transform(each_pass, scope, carry, theta, operands, step):
        def inner(scope_fn, repack_fn, variable_groups, rng_groups):
            # The call's own scope functions, which the program reads where it is traced: the first call.
            held.update({"scope": scope_fn, "repack": repack_fn, "pass": each_pass})
            return traced(variable_groups, carry, theta, operands, step)

        return lift.pack(inner, (True,), (True,), (False,), name='once')(scope)

    def run(module, carry, theta, operands, step):
        return lift_direct_transform(transform, (one_pass,), module, carry, theta, operands, step)

    return run
