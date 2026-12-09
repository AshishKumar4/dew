"""A loop's stops (`RowStop`): which tokens of an inference call stop its passes, and after which pass. One
schedule runs a stop for every driver of passes (`Stopping`: the standard loop's `looping._Passes.stopping`,
and a loop driving its own passes, `looping._driven`), each handing it only its pass, its exit and what
follows each pass; what the stop leaves (`Stopped`) is handed on by `stopped_on`, and a stop is refused
where no pass stops (`refuse_stop`). A stopping pass runs over the batch rows still looping alone where its
call allows (`compactable`, `compacted`). A pass is skipped, or run over one bucket of rows, under a switch
whose branches' sows agree (`sown_switch`), the switch a count of passes given per call skips its passes
by too (`looping._Passes.counted_step`).

The drivers keep their callbacks and their caches and publications; the stop's state, its policy and the
rows it compacts are this module's.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import lift
from flax.linen.transforms import lift_direct_transform
from jax.sharding import NamedSharding

from dew.batch import Coordinates
from dew.nn.dense import captures_any_method

from ..protocols import EXIT_PASSES, EXITS
from .decoder_fields import early_exits_refused
from .decoder_stack import Loop

NEVER_EXITS = -1e4
"""The exit-gate logit a pass that did not run exits by: one a call's count left unrun
(`looping.never_exiting`), or one a stop skipped (`Stopping.passes`). Its chance of exiting, `sigmoid` of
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
    `looping._gate_stop`) maps one exit for each pass but the last instead, each its gate logit alone
    (no states; `NEVER_EXITS` where the stop has not read it), then the exit just read, whole: one tree at
    every pass, which a scan of the passes hands it (`Stopping.rolls`). The tokens stopped: a row's
    together where it stops rows (a decision's rows, each a document of a packed window:
    `dew.decision.model.DecisionModel.row_stop`; a row's exit gate,
    `Loop.exit_by='row'`), or each token alone (a gate exiting by token). A stopped token keeps that
    pass's exit state, the layers after the block run on it once; each later pass runs only where some
    real token has not stopped, and under a row-wise stop in scoring over the batch rows still looping
    alone (`compacted`). A training step, a cached call, an initialization and a call collecting every
    pass's exit run every pass (`looping.run_loop`, `Loop.drive`). A loop under an exit threshold stops at
    its gate's (`looping._gate_stop`), and refuses a call's own."""

    rule: Callable[[Sequence[PassExit]], jax.Array]
    after: frozenset[int]
    slotted: bool = False

    def __post_init__(self):
        if not self.after or min(self.after) < 1:
            raise ValueError(f"a stop reads the exit after a pass, counted from 1, not after "
                             f"{sorted(self.after)}")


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
    which the standard loop and a loop driving its own passes (`Loop.drive`) each hand only their pass, exit
    and cache: its tokens stopped so far (`exited`), the pass each stopped at (`chosen`, the last for those
    none stopped), the state each keeps (`kept`), the gate logits of the exits its rule has read (`logits`,
    `[steps - 1, B, S, 1]`, `NEVER_EXITS` where unread), and the batch rows each later pass ran (`widths`).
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


def refuse_stop(model, loop: Loop, stop: RowStop, *, train: bool, decode: bool) -> None:
    """Refuse a call's own `stop` (`looping.run_loop`, `Loop.drive`) where its passes run every pass (a
    training step, a cached call, an initialization, a call collecting every pass's exit, a capture of every
    method, whose helpers no switch returns), where it reads no exit before `loop`'s last, or where the
    loop's earlier passes exit with no state of their own: the loop's own rule refusing `Loop.exits` (an
    Euler loop's, a reinjecting one's) or the decoder's (`decoder_fields.early_exits_refused`: messages over
    attention residuals)."""
    if train or decode or model.is_initializing():
        raise ValueError("a row stop stops an inference call's passes, uncached: no training step, cached "
                         "call or initialization runs one")
    if max(stop.after) >= loop.steps:
        raise ValueError(f"a stop reading the exit after pass {max(stop.after)} reads none of a loop of "
                         f"{loop.steps} passes, whose last exits with the call")
    if model.is_mutable_collection(EXITS):
        raise ValueError("a call collecting every pass's exit (`exits`) runs every pass, stopping none")
    if captures_any_method(model):
        raise ValueError("a row stop skips its passes under switches, which return no method's non-array "
                         "return: capture the modules' calls (capture_intermediates=True)")
    try:
        dataclasses.replace(loop, exits=True)
    except ValueError as refused:
        raise ValueError(f"a row stop hands on a pass's exit, which this loop's earlier passes leave none "
                         f"of: {refused}") from None
    if (reason := early_exits_refused(model)) is not None:
        raise ValueError(f"a row stop hands on a pass's exit, which this decoder's earlier passes leave none "
                         f"of: {reason}")


def refuse_run_stop(model, stop: RowStop, *, train: bool, decode: bool, passes) -> None:
    """Refuse a call's own `stop` where `looping.run_loop` runs no loop of one block whose passes it chooses:
    a model looping none of its layers, a count of passes given per call, a loop stopping at its gate's
    threshold and a loop over several blocks; then as any driver of passes refuses one (`refuse_stop`)."""
    loop = model.loop
    if loop is None:
        raise ValueError("a row stop is given a model that loops none of its layers")
    if passes is not None:
        raise ValueError("a count of passes given per call and a row stop each choose the passes a call runs")
    if loop.exit_threshold is not None:
        raise ValueError("a loop under an exit threshold stops at its gate (Loop.exit_threshold): a call "
                         "stops by one rule, the gate's or its own")
    if loop.blocks is not None:
        raise ValueError("a loop over several blocks runs every pass of each (Loop.blocks)")
    refuse_stop(model, loop, stop, train=train, decode=decode)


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
    """Whether `node` is a call's token coordinates (`dew.batch.Coordinates`), whose arrays are its rows'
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
    (`compactable`)."""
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
            return jnp.asarray(leaf)[picked] if rowed(leaf) else leaf
        return jax.tree.map(row_of, tree, is_leaf=_coordinates)

    def put(full_tree, part, picked):
        return jax.tree.map(lambda full, each: full.at[picked].set(each) if rowed(full) else each,
                            full_tree, part)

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
    the branches agree, as `lax.switch` asks (`_shaped_like`); a branch returning None returns the last's
    outputs, zero. A skipped pass's sows are zero; a reader weighs them by the count it gave
    (`looping.run_loop`'s `passes`)."""
    count = len(branches)

    def transform(*parts):
        functions, (scope, index, *operands) = parts[:count], parts[count:]

        def inner(scope_fn, repack_fn, variable_groups, rng_groups):
            def branch(function, *operands):
                scope = scope_fn(variable_groups, rng_groups)
                return function(scope, *operands), repack_fn(scope)

            pure = [functools.partial(branch, function) for function in functions]
            shaped, sown = jax.eval_shape(pure[-1], *operands)

            def agreeing(function):
                def run(*operands):
                    out, variables = function(*operands)
                    return (jax.tree.map(_zero_like, shaped) if out is None else out,
                            _shaped_like(variables, sown))
                return run

            return jax.lax.switch(index, [agreeing(function) for function in pure], *operands)

        return lift.pack(inner, (True,), (True,), (True,), name='switch')(scope)

    return lift_direct_transform(transform, tuple(branches), module, index, *operands)


def _shaped_like(value, shape):
    """`value` (a branch's collections) in `shape`'s tree (the pass's, `jax.eval_shape`'s): each entry
    `value` holds at a place of `shape` kept, each it lacks zeros of its shape; each container rebuilt as
    `shape`'s own type (a `FrozenDict`, a `dict`, a tuple of sows), so the branches' trees agree."""
    rebuilt: Callable[..., object] = type(shape)
    if isinstance(shape, Mapping):
        held = value if isinstance(value, Mapping) else {}
        return rebuilt({key: _shaped_like(held.get(key), each) for key, each in shape.items()})
    if isinstance(shape, (tuple, list)):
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
