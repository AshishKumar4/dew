"""A loop's stops (`RowStop`): which tokens of an inference call stop its passes at an exit threshold's gate,
and after which pass, by the gate's distribution of exits over the passes (`exit_log_distribution`), which
its training objective weighs the passes by (`looping.exit_objective`). One schedule runs a stop for every
driver of passes (`Stopping`, the standard loop's `looping._Passes.stopping`), each handing it only its pass,
its exit and what follows each pass; what the stop leaves (`Stopped`) is handed on by `stopped_on`. A
stopping pass runs over the batch rows still looping alone where its call allows (`compactable`,
`compacted`). A pass is skipped, or run over one bucket of rows, under a switch whose branches' sows agree
(`sown_switch`), the switch a count of passes given per call skips its passes by too
(`looping._Passes.counted_step`).

The drivers keep their callbacks and their caches and publications; the stop's state, its policy and the
rows it compacts are this module's.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import lift
from flax.linen.transforms import lift_direct_transform
from flax.traverse_util import flatten_dict
from jax.sharding import NamedSharding

from dew.layout import Coordinates

from ..nested import nested
from ..pass_rules import MemoryBank
from ..precision import at_least_fp32, softplus
from ..protocols import EXIT_PASSES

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
    where it compacted none)."""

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
    A token of no real row (`real`, a pass's padding) is never waited for."""

    stop: RowStop
    steps: int
    real: jax.Array
    kept: jax.Array | None = None
    logits: jax.Array | None = None
    history: list[PassExit] = dataclasses.field(default_factory=list)
    """The exits an unslotted rule has read (`RowStop.slotted`), whole, in pass order."""
    widths: list[jax.Array] = dataclasses.field(default_factory=list)
    exited: jax.Array = dataclasses.field(init=False)
    chosen: jax.Array = dataclasses.field(init=False)

    def __post_init__(self):
        self.exited = jnp.zeros(self.real.shape, bool)
        self.chosen = jnp.full(self.real.shape, self.steps - 1, jnp.int32)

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

    @property
    def rows(self) -> jax.Array:
        """The batch rows whose every real token has stopped `[B]`, which `compacted` leaves out."""
        return jnp.all(self.exited | ~self.real, axis=1)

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
        (`compacted`), its batch rows counted (`count`)."""
        self.count(compact)
        running = functools.partial(run, step=step, rows=self.rows if compact else None, normed=normed)
        return sown_switch((~self.done).astype(jnp.int32), (_held_carry, running), model, state)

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
                logits = jnp.full((self.steps - 1, *read.logit.shape), NEVER_EXITS, read.logit.dtype)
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
                self.logits = jnp.full((self.steps - 1, *read.logit.shape), NEVER_EXITS, read.logit.dtype)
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

    def count(self, compacting: bool) -> None:
        """Count a later pass about to run: none where every real token has stopped, else the smallest of the
        batch's halvings holding the rows still looping where it compacts them (`compacted`), the batch where
        not."""
        batch = self.real.shape[0]
        sizes = _buckets(batch)
        width = jnp.asarray(sizes)[_bucket(sizes, jnp.sum(~self.rows))] if compacting else batch
        self.widths.append(jnp.where(self.done, 0, width).astype(jnp.int32))

    def stopped(self) -> Stopped:
        assert self.kept is not None, "a stop reads the exit of some pass before the last (`RowStop.after`)"
        # A pass's count alone, or a scan's of its passes at once.
        return Stopped(self.kept, self.exited, self.chosen,
                       jnp.concatenate([jnp.atleast_1d(width) for width in self.widths]))


def _held_carry(module, carry):
    """A pass a stop skips: its carry as it stands."""
    return carry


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
    `[B, S // rate, D]` holds the rows alone, and a pass reading or leaving one runs over every row."""
    return all(_coordinates(leaf) or not isinstance(leaf, jax.Array | np.ndarray) or leaf.ndim == 0
               or leaf.shape[0] != batch or leaf.shape[:2] == (batch, length)
               for leaf in jax.tree.leaves(tree, is_leaf=_coordinates))


def _coordinates(node) -> bool:
    """Whether `node` is a call's token coordinates (`dew.layout.Coordinates`), whose arrays are its rows'
    own (its tokens' fields `[B, S]`, its documents' `firsts` and forks' parents `[B, D]`, each numbered
    within its row) but for positions every row shares (`[S]`, `Coordinates.places`): `compacted` gathers
    them by row (`_coordinates_of_rows`)."""
    return isinstance(node, Coordinates)


def _coordinates_of_rows(coordinates: Coordinates, picked: jax.Array) -> Coordinates:
    """`coordinates` of the rows `picked`: each array of a row a field (two axes or more) gathered by row,
    the positions every row shares (one axis, `[S]`) kept."""
    return jax.tree.map(lambda array: jnp.asarray(array)[picked] if jnp.ndim(array) >= 2 else array,
                        coordinates)


def _buckets(batch: int) -> list[int]:
    """The batch's halvings a compacted pass runs over (`compacted`), `[B, B // 2, ..., 1]`."""
    sizes = [batch]
    while sizes[-1] > 1:
        sizes.append(sizes[-1] // 2)
    return sizes


def _bucket(sizes: Sequence[int], looping: jax.Array) -> jax.Array:
    """The index of the smallest of `sizes` (`_buckets`) that holds `looping` rows."""
    return jnp.sum(jnp.asarray(sizes) >= looping) - 1


def compacted(ran: Callable, module, carry, operands, rows: jax.Array, length: int, whole=None):
    """`ran(module, carry, operands)`'s pass over the rows of `carry` still looping (`rows` the batch rows
    whose every real token has stopped), gathered into the smallest of the batch's halvings that holds them
    (`_buckets`, one program a size under `lax.switch`), with every array of `operands` whose leading axes
    are the call's rows and its `length` tokens (its inputs, the publications the pass reads, the block's
    input, the step norm's input), and scattered back: a pass over fewer rows computes fewer, a row that
    stopped none (row 12927). `ran` returns the pass's carry and what the pass leaves beside it (its
    publications), each row's scattered into `whole` (the last pass's) where given. The call's coordinates
    gather by row (`_coordinates_of_rows`). A row in the bucket beside them runs the pass too, its state no
    output reads. A call holding a row-holding array beside them runs its passes over every row
    (`compactable`). A messaged loop's memory lanes and pending total (`MemoryBank`) gather and scatter by
    their rows, their second axis."""
    batch = rows.shape[0]
    sizes = _buckets(batch)
    # The rows still looping first; the smallest size that holds them.
    order = jnp.argsort(rows, stable=True)
    index = _bucket(sizes, jnp.sum(~rows))

    def rowed(leaf) -> bool:
        # A row's array: its leading axes the call's rows and tokens (a state, its bank, an input, a mask, a
        # publication), not a table of the tokens' (a position's rotation), whatever its sizes.
        return isinstance(leaf, jax.Array | np.ndarray) and leaf.shape[:2] == (batch, length)

    def taken(tree, picked):
        def row_of(leaf):
            if _coordinates(leaf):
                return _coordinates_of_rows(leaf, picked)
            if isinstance(leaf, MemoryBank):
                return MemoryBank(row_of(leaf.point), leaf.lanes[:, picked], leaf.pending[:, picked])
            return jnp.asarray(leaf)[picked] if rowed(leaf) else leaf
        return jax.tree.map(row_of, tree,
                            is_leaf=lambda node: _coordinates(node) or isinstance(node, MemoryBank))

    def put(full_tree, part, picked):
        def placed(full, each):
            if isinstance(full, MemoryBank):
                return MemoryBank(placed(full.point, each.point), full.lanes.at[:, picked].set(each.lanes),
                                  full.pending.at[:, picked].set(each.pending))
            return full.at[picked].set(each) if rowed(full) else each
        return jax.tree.map(placed, full_tree, part, is_leaf=lambda node: isinstance(node, MemoryBank))

    def bucket(size: int):
        def run(module, carry):
            picked = order[:size]
            state, left = ran(module, taken(carry, picked), taken(operands, picked))
            return put(carry, state, picked), left if whole is None else put(whole, left, picked)
        return run
    return sown_switch(index, tuple(bucket(size) for size in sizes), module, carry)


def sown_switch(index, branches, module, *operands):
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
            shaped, sown = jax.eval_shape(pure[-1], *operands)

            def agreeing(function):
                def run(*operands):
                    out, variables = function(*operands)
                    # Where the branch returns None, the pass's outputs there zero (a None of the pass's own
                    # outputs, an empty tree, stays one).
                    filled = jax.tree.map(
                        lambda held, shape: jax.tree.map(_zero_like, shape) if held is None else held, out,
                        shaped, is_leaf=lambda held: held is None)
                    return filled, _shaped_like(variables, sown)
                return run

            switched = jax.lax.switch(index, [agreeing(function) for function in pure], *operands)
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
    return jax.tree.map(_zero_like, shape)


def _zero_like(shape: jax.ShapeDtypeStruct) -> jax.Array:
    """A zero typed as the pass's own entry `shape` is, which a zero of its shape alone would differ from:
    varying over the manual axes it varies over (a batch-split forward's statistic under `shard_map`, its
    rows' maxima), placed as it is on a mesh whose types carry the split."""
    placed = shape.sharding if isinstance(shape.sharding, NamedSharding) else None
    zero = jnp.zeros(shape.shape, shape.dtype, out_sharding=placed)
    manual = shape.manual_axis_type
    if manual is not None and manual.varying:
        # Both at once on a mesh of manual and explicit axes (a `shard_map` over one of its axes).
        return jax.lax.pcast(zero, tuple(sorted(manual.varying)), to="varying")
    return zero


def traced_once(stepped: Callable, *, exit_stop: bool, enter_stop: bool, exits: bool) -> Callable:
    """A loop's later pass (`stepped`, its scan's body: `looping._Passes.stepped`) as a Flax module function
    `(module, carry, theta, operands, step)`, each call of which runs one nested program (`dew.nn.nested`, a
    jit within the step's trace) traced once for every call of the same form, as Flax's lifted jit runs a
    module's function: the module's collections, the carry, θ, the operands every pass reads (the block's
    per-layer inputs, the prelude's publications, its injected input) and its step (its routers' rows,
    `Loop.router_weights`) its arguments, so the program holds no value of the trace around it and each
    pass's call reuses the first's trace. A pass draws no randomness here (`_Passes.fixed`: a step whose
    block draws from any stream keeps the scan, one rounding its quantized gradients stochastically traces
    its passes apart), so the program takes no PRNG."""
    held: dict[str, Callable] = {}

    def program(variable_groups, carry, theta, operands, step):
        scope = held["scope"](variable_groups, ())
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
