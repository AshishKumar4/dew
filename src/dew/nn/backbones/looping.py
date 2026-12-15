"""A looped decoder's passes (`Loop`): the prelude, the block's first pass, its later passes under one
scan, and the coda.

The block's later passes are one body under flax's scan over the passes, so a step's program holds the
first pass and one later pass whatever the loop's count: Dory's at four loops traces two passes, not four.
With scanned layers, a residual walk can scan passes too. By default a training loop calls one
traced body per later pass to avoid stacking and copying each pass's saved residuals. A count given
per call (`counted_step`) and a training step drawing dropout masks keep the scan and its split keys.
The scan stacks what each later pass writes (`WRITTEN`) on a leading pass axis under the block's own layer
names, and the stack holds them as each pass stores them (`PassStack`). Under `shared_cache` every later
pass starts from the cache as the step entered it and only the last pass's writes stay
(`SharedPassView`): the passes before it carry the cache through the scan, each reading the step's
entering cache in place of the one the pass before left, and the carry is dropped; the last runs after
the scan, as the first does. What a pass sows, a router's or attention's statistics or captured
intermediates, extends the step's sows pass by pass, as the unrolled passes' did, a router's and
attention's at the block's own layer names (`BY_CALL`), each pass a call of the same weights. The
passes before the last `backprop_steps` pass no gradient back: the cut is static, the passes before it
apart from the pass it cuts, traced on its own, and from those after it, so no pass before it keeps
residuals or runs a backward. Where every pass exits (`Loop.exiting`: an exit gate, or `exits`) each
pass's exit state leaves as the last pass's does, the coda run on its output under its own cache
entries: inside the scan, before the pass it precedes (`ExitingPass`), its states the scan's outputs and
sown after it in pass order (`_sown_exits`); a decode's exits write their codas' caches pass by pass, so
its later passes are traced one by one.

A count of passes given per call (`run_loop`'s `passes`, a count drawn per microbatch) runs under one scan
of every pass the loop's `steps` allow, each pass a branch of `lax.cond` (`lax.switch` under a cut): run
where its step is below the count, skipped otherwise, and before the cut the count's last passes leave,
run passing no gradient back; one program for every count, each skipped pass costing nothing.

An inference call's passes stop under an exit threshold at its gate (`loop_stopping.RowStop`, `_gate_stop`),
its state, schedule and compaction `loop_stopping`'s: the drivers here hand it their passes, exits and
caches (`_Passes.stopping`). A caller stopping rows by a rule of its own drives the loop's pieces itself
(`LoopPiece`).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import math
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.core import lift, meta
from flax.core.scope import DenyList
from flax.linen.transforms import lift_direct_transform
from flax.traverse_util import flatten_dict, unflatten_dict

from dew import _cache, _records
from dew.batch import FROZEN, merge, part, sows_appended, thaw, unboxed
from dew.mesh import FSDP_AXIS, LogicalAxisRules, axis_rules, logical_spec, mesh_axes, spec_axes
from dew.nn.dense import captures_any_method, watched_or_owned

from .. import programs
from ..attention_residuals import (
    LayerRows,
    PassRead,
    ReadBank,
    SpanReads,
    SpanState,
    shifted_input,
    unshifted_output,
)
from ..dropout import adapter_dropout
from ..kv_cache import row_axis
from ..moe import pass_weighed, passed_with
from ..nested import nested
from ..pass_rules import (
    MemoryBank,
    ResidualReads,
    TimedStep,
    TimeReads,
    answers_refined,
    bank_lanes,
    bank_point,
    core_read,
    draw_reads,
    evaluation_plan,
    exit_buffers,
    exits_filled,
    first_core_read,
    gradient_taps,
    later_times,
    loop_keys,
    over_streams,
    plan_steps,
    refuse_refined,
    scan_left,
    state_times,
    taps_read,
    taps_relayed,
    taps_stopped,
    theta_moved,
    walk,
    walked_moved,
    walked_point,
)
from ..precision import at_least_fp32, softplus
from ..protocols import (
    COPIES,
    EXIT_PASSES,
    EXITS,
    GATHERED_COPY,
    REFINEMENT,
    BankedStacks,
    Looped,
    LoopGathering,
    fixed_remat,
)
from ..sharding import (
    RESIDUAL,
    constrained,
    explicit_over,
    gathered_over,
    handed_over,
    on_shards,
    parameter_path,
    placed_layout,
    splits_beside,
    stacked_axes,
    stored_at,
    typed_on,
)
from .decoder_stack import BY_CALL, WRITTEN, Loop, PassView, SharedPassView, banked_collections
from .layer_names import group_layers
from .loop_stopping import (
    NEVER_EXITS,
    PassExit,
    RowStop,
    Stopped,
    Stopping,
    compactable,
    compacted,
    sown_switch,
    stopped_on,
)
from .loop_window import counted_branch, cut_window, window_taken


def _preamble(model, loop: Loop, x, injected, *, stop: bool, normed=None, theta=None):
    """A later pass's input from the state the pass before left: normed under `step_norm` (by `normed`,
    the norm the exit gate already read, where it read this state with no coda between), cut from the
    gradient where `stop` says, the block's input added back under `reinject`, or the block's input moved
    toward the state by θ under `implicit` (`a + θ⊙(h - a)`, `a` the block's input, θ the pass's own,
    `theta`, which `_theta` gives an implicit loop alone), or by its rule (`Loop.rule`) of them and its own
    parameters (`theta` then the pair)."""
    if loop.step_norm:
        x = model.norm(x) if normed is None else normed
    x = _stopped(x, stop)
    if loop.reinject:
        x = model.norm(x + injected)
    if theta is not None and loop.rule is not None and not isinstance(loop.rule, ResidualReads):
        # A rule's input (`Loop.rule`): the pass's θ and its own parameters (`_theta`).
        theta, own = theta
        x = loop.rule.entered(injected, x, theta, own)
    elif theta is not None:
        x = injected + theta_moved(theta, x - injected)
    return x


def _stopped(value, stop):
    """`value` cut from the gradient where `stop` says: a static bool, or a traced one (a count of passes
    given per call, whose cut moves with it, `_Passes.counted_step`), which the gradient passes through
    where false."""
    if isinstance(stop, bool):
        return jax.tree.map(jax.lax.stop_gradient, value) if stop else value
    return jax.tree.map(lambda leaf: jnp.where(stop, jax.lax.stop_gradient(leaf), leaf), value)


def _theta(model, loop: Loop, steps: range, *, rows: bool = False):
    """The θ the later passes of `steps` read, under `implicit`: `model.loop_theta`, one every pass reads, or
    with `theta_passes` its row t - 1 for pass t, a pass's own: one pass's row, or with `rows` the passes'
    rows `[len(steps), d]` (None where they read one θ); None where the loop is not implicit. Under a rule
    (`Loop.rule`), θ and the rule's own parameters (`model.loop_rule`), each rowed as θ is. Under residual
    reads (`ResidualReads`), the weights each pass's reads take over their rows in the walk that trains
    (`later_times`), a pass's own, or with `rows` the passes' `[len(steps), rows]`."""
    reads = residual_reads(loop)
    if reads is not None:
        times = later_times(loop, steps)
        indices = jnp.arange(steps.start - 1, steps.stop - 1) if rows else steps.start - 1
        return reads.row_weights(index=indices, tau=jnp.asarray(times) if rows else times[0])
    if not loop.implicit or (rows and loop.theta_passes is None):
        return None
    held = model.loop_theta if loop.rule is None else (model.loop_theta, model.loop_rule)
    if loop.theta_passes is None:
        return held
    return jax.tree.map(lambda leaf: leaf[steps.start - 1:steps.stop - 1] if rows else leaf[steps.start - 1],
                        held)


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


EXIT_ENTROPY = 0.1
"""The exit objective's entropy weight β (`exit_objective`) a run that draws a fresh exit gate trains it under
where it states none: Ouro's for its first pretraining stage, which trained its gates from their
initialization, before it lowered β to 0.05 for the stages after (arXiv 2510.25741 v4, section 4.3.1 and its
training table)."""


def never_exiting(logits: Sequence[jax.Array], ran: Sequence[jax.Array | bool]) -> tuple[jax.Array, ...]:
    """Every pass's exit-gate `logits` (`Looped.exit_passes`), each earlier pass's at `NEVER_EXITS` where it
    did not run (`ran`, a count of passes given per call, `run_loop`'s `passes`): its share the last
    pass's, the pass the count stops at. A gate's last logit, the stack's own output's, is that pass's,
    which always runs."""
    if not logits or all(each is True for each in ran):
        return tuple(logits)
    if len(logits) - len(ran) not in (0, 1):
        raise ValueError(f"{len(logits)} exit-gate logits for {len(ran)} passes' exits")
    return (*(jnp.where(valid, logit, jnp.asarray(NEVER_EXITS, logit.dtype))
              for logit, valid in zip(logits[:len(ran)], ran, strict=True)), *logits[len(ran):])


def exit_objective(pass_losses: Sequence[jax.Array], logits: Sequence[jax.Array], entropy_weight: float,
                   dtype: jnp.dtype) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Ouro's exit objective (arXiv 2510.25741) per token, in `dtype`, from each pass's loss `[B, S]` and
    every pass's exit-gate logit `[B, S, 1]`: the loss expected under the exit distribution
    (`exit_log_distribution`) less `entropy_weight` times that distribution's entropy, the expectation
    and the entropy. Read from the log probabilities, so a hazard that rounds to one leaves every gradient
    finite. Every objective that trains a looped decoder's gate weighs its passes so."""
    log_chances = exit_log_distribution(logits).astype(dtype)
    chances = jnp.exp(log_chances)
    expected = jnp.sum(chances * jnp.stack(pass_losses).astype(dtype), axis=0)
    entropy = -jnp.sum(chances * log_chances, axis=0)
    return expected - jnp.asarray(entropy_weight, dtype) * entropy, expected, entropy


def exit_choice(logits: Sequence[jax.Array], threshold: float) -> jax.Array:
    """The pass each token exits at under `threshold` (`Loop.exit_threshold`), from the exit-gate logits
    of every pass before the last: the first whose cumulative exit probability
    (`exit_log_distribution`) reaches it (`reached`), the last pass (`len(logits)`) where none before it does
    (OuroForCausalLM.forward's `exit_threshold`). Each pass's reach is read from its own and the earlier
    passes' logits alone, as a loop stopping its passes reads it (`_Passes.stopping`)."""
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


def _gate_stop(loop: Loop) -> RowStop:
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


def damped(x, out, steps: int):
    """The state `x` moved toward the block's output `out` by a pass's share of `steps`, `x + (out - x) /
    steps`, in at least fp32 and cast back to `x`'s dtype, in fastino GLiDE's order (glide/recurrent.py
    `_lerp`: the state widened, the difference of the widened output and it, scaled, added back): an
    Euler loop's pass (`Loop.euler`)."""
    wide = at_least_fp32(x.dtype)
    held = x.astype(wide)
    return (held + (1.0 / steps) * (out.astype(wide) - held)).astype(x.dtype)


def _stepped(loop: Loop, out, x, injected):
    """A later pass's state from the block's output `out` over its input `x`: under `implicit` the block's
    step taken from the block's input (`out + (a - x)`), under `euler` the input moved toward the output
    (`damped`), the output itself otherwise."""
    if loop.euler:
        return damped(x, out, loop.steps)
    return out + (injected - x) if loop.implicit else out


@dataclasses.dataclass
class PassStack:
    """What later passes write, stacked on a leading pass axis as a scan over `views`' passes reads it,
    and each pass's back where the unrolled passes put it. A collection a stack writes (`WRITTEN`) holds
    a pass's layer entries under the names its view (`PassView`) stores them by, but for what a pass
    observes of the block's weights (`BY_CALL`); under `shared`, and for those, every pass's entries are
    the block's own, its sows extending them in pass order, and under `shared` the cache is the
    scan's carry, which comes back dropped. What a pass sows elsewhere (`appended`: captured
    intermediates, a name of no layer) extends the tuples it sows into at each leaf, pass by pass, as
    the unrolled passes' sows did. Unstacked (`stacked=False`), its one view's pass is mapped alone, as one
    call of a pass's program (`_Passes.once`) reads it: its entries unstacked, each sow made afresh and
    appended after it, so every pass's call sees the same tree. Flax calls `inside` before `outside`
    within one trace, which holding the tree relies on."""

    views: Sequence[PassView | ExitingPass]
    shared: bool = False
    appended: frozenset[str] = frozenset()
    stacked: bool = True
    held: dict = dataclasses.field(default_factory=dict)

    def _per_pass(self, collection: str) -> bool:
        """Whether `collection` keeps each pass's layer entries apart, under the pass's own names: none of
        what a pass observes of the block's weights (`BY_CALL`), which every pass sows at their names."""
        return collection in WRITTEN and collection not in BY_CALL and not self.shared

    def inside(self, variables: Mapping[str, Mapping]) -> dict:
        self.held = {collection: dict(tree) for collection, tree in variables.items()}
        out = {}
        for collection, tree in self.held.items():
            if self.shared and collection == 'cache':
                # The scan's carry, which each pass replaces with the step's entering cache.
                out[collection] = tree
            elif self._per_pass(collection):
                named = [view.layers(tree) for view in self.views]
                out[collection] = (jax.tree.map(lambda *rows: jnp.stack(rows), *named)
                                   if self.stacked else named[0])
            else:
                # Each pass sows afresh; `outside` appends its sows to the step's.
                out[collection] = {}
        return out

    def outside(self, variables: Mapping[str, Mapping]) -> dict:
        out = {collection: dict(tree) for collection, tree in self.held.items()}
        for collection, tree in variables.items():
            if self.shared and collection == 'cache':
                continue
            kept = out.setdefault(collection, {})
            separate = [name for name in tree if group_layers(name)] if self._per_pass(collection) else []
            for index, view in enumerate(self.views):
                entries = (jax.tree.map(lambda leaf, index=index: leaf[index], dict(tree))
                           if self.stacked else dict(tree))
                for name in separate:
                    kept[view.stored(name)] = entries.pop(name)
                if entries:
                    kept = sows_appended(kept, entries)
            out[collection] = kept
        return out


@dataclasses.dataclass
class ExitingPass:
    """A later pass of a loop whose pass before it exits (`Loop.exits_at`), as one step of the scan over the
    passes sees what the stack writes: the exit of the pass before it, the coda run under that exit's own
    entries (`exit_offset`, `coda`), and its block under its own (`block`), each shown under its layers'
    own names (`PassView`)."""

    block: PassView
    coda: PassView

    def layers(self, tree: Mapping) -> dict:
        return {**self.coda.layers(tree), **self.block.layers(tree)}

    def stored(self, name: str) -> str:
        """The name the step's entry `name` is stored by: its block's or its coda's, by its layer."""
        run = group_layers(name)
        own = self.coda if run is not None and run.start >= self.coda.first else self.block
        return own.stored(name)


def pass_offset(loop: Loop, layers: int, step: int, block: int = 0) -> int:
    """Where later pass `step` (from 1) of block `block` of a `loop` over a stack of `layers` keeps its
    block's layer entries apart (`PassView.offset`): after the stack's, each pass's after the last's, and
    a block's after every earlier block's later passes' (`Loop.schedule`)."""
    schedule = loop.schedule(layers)
    earlier = sum((loop.steps - 1) * (end - first) for first, end in schedule[:block])
    first, end = schedule[block]
    return layers + earlier + (step - 1) * (end - first)


def exit_offset(loop: Loop, layers: int, step: int) -> int:
    """Where pass `step`'s exit (from 0) keeps the entries of its coda, the layers after the block
    (`run_loop`'s exit states): after the later passes' own, which a shared cache's passes do not keep
    apart."""
    first, end = loop.span(layers)
    later = 0 if loop.shared_cache else (loop.steps - 1) * (end - first)
    return layers + later + step * (layers - end)


def pass_entries(loop: Loop, layers: int, runs: Sequence[tuple[int, int]] | None = None
                 ) -> tuple[tuple[int, int, int], ...]:
    """Each entry a `loop`'s passes keep beyond the stack's own, as `(stored first layer, first layer,
    count)` over the stack's `runs` of `(first, count)` layers (one layer each where None, a store banked
    by run's runs where given): each later pass's block's under a cache of its own (`shared_cache` off),
    and where passes exit, each exit's coda's (`pass_offset`, `exit_offset`, `Loop.exits_at`); a run's name
    moves with its first layer (`PassView`)."""
    runs = tuple((layer, 1) for layer in range(layers)) if runs is None else tuple(runs)
    # A decode cache keeps one block's passes (`Loop.blocks`).
    first, end = loop.span(layers)
    block = [(start, count) for start, count in runs if first <= start < end]
    coda = [(start, count) for start, count in runs if start >= end]
    entries = [] if loop.shared_cache else [
        (pass_offset(loop, layers, step) + start - first, start, count)
        for step in range(1, loop.steps) for start, count in block]
    if loop.exiting and loop.exit_at == "coda" and end < layers:
        # A gate on the block's output runs a cached call's coda once, on the states it selects
        # (`Loop.exit_at`): no exit's coda keeps a cache.
        entries += [(exit_offset(loop, layers, step) + start - end, start, count)
                    for step in range(loop.steps - 1) if loop.exits_at(step) for start, count in coda]
    return tuple(entries)


def _passed(module, x, bank, *, block: tuple[int, int] | None, train: bool, decode: bool, store=None,
            **inputs):
    """One pass of a loop's block over `x`, reading the bank the pass before left, and the bank it leaves
    with the store it leaves: under `Loop.messages` the block a message block at a time
    (`CrossPass.blocks`), each block's residual summary (`residual_summary`) banked on axis 2
    (`[B, S, blocks, D]`) and every layer reading `bank` (None in a first pass); else the block at once and
    no bank. The pass's layers read their providers' publications from a copy of `store` (the prelude's,
    which every pass enters with) and leave their own in it, one store across its message blocks, so a
    layer reads its provider's own pass's publication or the prelude's, never another pass's (row 12929)."""
    from .decoder_stages import LOOPED

    messages = module.loop.messages
    store = None if store is None else dict(store)
    # The block's like layers one scan a pass where the run names no layer scan (`_part`).
    with contextlib.nullcontext() if decode else _records.scoped(LOOPED, value=True):
        if residual_reads(module.loop) is not None:
            return _read_pass(module, x, bank, block=block, train=train, decode=decode, store=store, **inputs)
        if messages is None:
            return (module.stack(x, span=block, train=train, decode=decode, kv_store=store, **inputs), None,
                    store)
        first, end = block or (0, module.num_layers)
        summaries = []
        for span in messages.blocks(first, end):
            x = module.stack(x, span=span, train=train, decode=decode, prior_bank=bank, kv_store=store,
                             **inputs)
            summaries.append(module.residual_summary(x))
        return x, jnp.stack(summaries, axis=2), store


def residual_reads(loop: Loop | None) -> ResidualReads | None:
    """`loop`'s residual reads (`Loop.rule`), None where it moves its later passes some other way."""
    return loop.rule if loop is not None and isinstance(loop.rule, ResidualReads) else None


def _forms_offsets(module) -> bool:
    """Whether a residual-read loop's first pass records its sub-blocks' offsets: where a later evaluation
    reads them, or a caller collects the walk's ends (`REFINEMENT`); a call of one pass forms none."""
    collecting = (answers_refined(module.loop) and module.is_mutable_collection(REFINEMENT)
                  and not module.is_initializing())
    reads = residual_reads(module.loop)
    return module.loop.steps > 1 or collecting or (reads is not None and reads.core_read)


def _stream_dtype(module, x) -> jnp.dtype:
    """The dtype a looped block's stream holds inside it: at least float32 under the looped model's
    `residual_in_fp32`, which its stack widens to, else the block's input's."""
    return at_least_fp32(x.dtype) if module.residual_in_fp32 else x.dtype


def _read_pass(module, x, bank, *, block: tuple[int, int] | None, train: bool, decode: bool, store, **inputs):
    """One pass of a residual-read loop's block (`ResidualReads`) over its input `x`: its first (`bank` None),
    the block as the decoder runs it, its sub-blocks' offsets recorded in at least float32 where a later
    evaluation or a caller reads them (`_forms_offsets`; none else); a later one, the evaluation of the point
    `bank` holds with its weights over the reads' rows (`_evaluated`). Its state, its offsets
    `[blocks, B, S, D]`, and the publications its layers left in `store`, one store across its layers."""
    reads = residual_reads(module.loop)
    assert reads is not None
    span = block or (0, module.num_layers)
    stack = functools.partial(module.stack, train=train, decode=decode, kv_store=store, **inputs)
    if bank is None:
        if not _forms_offsets(module):
            return stack(x, span=span), None, store
        grouped = _grouped(module, reads, train, decode)
        if grouped and _spans(module, reads, span):
            carried = stack(x, span=span, prior_bank=_recorded(x, reads, span))
            state, point = carried.stream, carried.state.written
            return (first_core_read(module, reads, x, point, state),
                    initial_bank(reads, point, _stream_dtype(module, x)), store)
        state, offsets = x, []
        # A training step's sub-blocks each one scan of their layers, as its later evaluations' read banks
        # run theirs (`_evaluated`), the decoder storing them a layer a run (`loop_spans`).
        from .decoder_stages import SCANNED_SPAN

        spanned = {"prior_bank": SCANNED_SPAN} if grouped else {}
        for start, end in reads.sub_blocks(span):
            opened = state
            state = stack(state, span=(start, end), **spanned)
            offsets.append(_offset(state, opened))
        point = jnp.stack(offsets)
        bank = initial_bank(reads, point, _stream_dtype(module, x))
        return first_core_read(module, reads, x, point, state), bank, store
    point, weights = bank
    state, offsets = _evaluated(module, reads, x, point, weights, span, stack)
    return state, offsets, store


def initial_bank(reads: ResidualReads, point: jax.Array, stream):
    """Initialize each memory lane with the total offset, leaving a memory-free point alone."""
    if not reads.memory_lanes:
        return point
    total = jnp.sum(point, axis=0).astype(stream)
    return MemoryBank(point, jnp.broadcast_to(total, (reads.memory_lanes, *total.shape)))


def _grouped(module, reads: ResidualReads, train: bool, decode: bool) -> bool:
    """Whether a training step's residual-read loop runs each sub-block's like layers as one scan, its first
    pass's whole and a later evaluation's past its first layer (`ReadBank`): sub-blocks of more than two
    layers, and a decoder whose stacks a store may bank and whose reads scan (`_scan_reads`)."""
    return (reads.block_size > 2 and train and not decode and isinstance(module, BankedStacks)
            and _scan_reads(module))


def _spans(module, reads: ResidualReads, span: tuple[int, int]) -> bool:
    """Whether a training pass over `span` (`_grouped`) runs its sub-blocks as one scan of their period
    (`SpanReads`): two or more sub-blocks whose layers repeat the first's, as the stack's scan keys read
    them, so one body runs each. Each sub-block traced apart, a pass traced, lowered and compiled every
    layer of its block, and a step every pass again (row 16551)."""
    first, end = span
    size, keys = reads.block_size, module.scan_keys
    return end - first > size and all(keys[layer] == keys[first + (layer - first) % size]
                                       for layer in range(first, end))


def _recorded(x, reads: ResidualReads, span: tuple[int, int]) -> SpanReads:
    """A first pass's sub-blocks as one scan of their period (`_spans`), each recording its offset in at least
    float32, reading nothing."""
    blocks = len(reads.sub_blocks(span))
    written = _span_buffer(x, blocks, at_least_fp32(x.dtype))
    state = SpanState(x, None, written, jnp.zeros((), jnp.int32))
    return SpanReads((), None, None, state, span[0], reads.block_size)


def _span_buffer(x, blocks: int, dtype) -> jax.Array:
    """`[blocks, *x.shape]` zeros in `dtype`, each row placed as `x` is: a span scan's offsets
    (`SpanState`)."""
    return jnp.broadcast_to(jnp.zeros_like(x, dtype)[None], (blocks, *x.shape))


def _span_reads(module, reads: ResidualReads, span: tuple[int, int], fixed: tuple, entered, weights
                ) -> SpanReads:
    """A later evaluation's sub-blocks as one scan of their period (`_spans`), opened at `entered`: each layer
    reads the stream's `fixed` sources (the block's input, the last estimate's offsets, the memory's read),
    the pass's finished sub-blocks and its partial offset, its site's bias and weights `ω` placed at those
    slots of the last sub-block's count (`DepthAttention.anchored`, `ResidualReads.sources`), zero at the
    rest, which its read masks."""
    first, end = span
    blocks = len(reads.sub_blocks(span))
    count = reads.source_count(span)
    assert count == len(fixed) + blocks, (count, len(fixed), blocks)
    wide = at_least_fp32(entered.dtype)

    def row(site, layer: int, *, mid: bool = False):
        # Every slot's key, as every source's bias below is padded to every slot.
        tables = site.read_parameters(loop_keys(module, reads))
        slots = list(reads.source_slots(span, layer, mid=mid))
        if (bias := tables.bias) is not None:
            tables = tables._replace(
                bias=jnp.zeros((bias.shape[0], count, bias.shape[2]), bias.dtype).at[:, slots].set(bias))
        starts = np.zeros(count, np.float64)
        starts[slots] = site.anchored
        partial = jnp.asarray(float(mid or (layer - first) % reads.block_size > 0), wide)
        return tables, jnp.asarray(starts, wide), partial

    def stacked(sites, *, mid: bool = False):
        return jax.tree.map(lambda *each: jnp.stack(each),
                            *(row(site, layer, mid=mid) for layer, site in zip(range(first, end), sites,
                                                                               strict=True)))

    parameters = LayerRows(stacked(module.loop_reads),
                           stacked(module.loop_mid_reads, mid=True) if reads.sublayers else None)
    finished, written = _span_buffer(entered, blocks, entered.dtype), _span_buffer(entered, blocks, wide)
    state = SpanState(entered, finished, written, jnp.zeros((), jnp.int32))
    eps = module.loop_reads[0].norm_eps
    return SpanReads(fixed, weights, parameters, state, first, reads.block_size, eps, reads.scaled,
                     reads.differential_attention)


def _scan_reads(module) -> bool:
    """Only resident banks with no stochastic layer or intercepted read can scan the same body."""
    from ..host_memory import on_host
    from .decoder_stages import scanned

    return (scanned() and not module.is_initializing() and not module.provides
            and not module.drops_masks and not adapter_dropout()
            and not on_host(module.variables.get("params", {}))
            and not any(watched_or_owned(site) for site in (*module.loop_reads, *module.loop_mid_reads)))


def _evaluated(module, reads: ResidualReads, a, incoming, weights, span: tuple[int, int], stack):
    """One later evaluation of the block `span` from its input `a` at the point `point` (`[blocks, B, S, D]`,
    a pass's offsets) under the reads' row `weights`: the stream starts at the anchor (`a`, moved by its
    shift where the reads hold one, `TimeReads.anchor_shift`) plus `previous_weight` times the point's sum,
    and each layer runs on it plus its read's departure (`DepthAttention.anchored`) over its sources, the
    shift it was handed, as its input's dtype kept it, taken back off its output, so the stream keeps the
    layer's own update. Its state, `a` plus every layer's update, and its sub-blocks' offsets in at least
    float32. Its routers read the reads' row weights on their rows of change (`Loop.router_deltas`),
    whoever evaluates it: a pass, a refined query."""
    with passed_with(weights if module.loop.router_deltas else None):
        return _evaluation(module, reads, a, incoming, weights, span, stack)


def _evaluation(module, reads: ResidualReads, a, incoming, weights, span: tuple[int, int], stack):
    """`_evaluated`'s evaluation, under its routers' weights."""
    first, _ = span
    stream = _stream_dtype(module, a)
    point, lanes = bank_point(incoming), bank_lanes(incoming)
    if reads.memory_lanes and lanes is None:
        lanes = bank_lanes(initial_bank(reads, point, stream))
    anchor = a.astype(stream)
    shifted_anchor = anchor
    if isinstance(reads.read_at, TimeReads) and reads.read_at.anchor_shift:
        shifted_anchor = anchor + module.loop_shift(over_streams(weights, anchor.ndim)).astype(stream)
    # The weight the stream gives the point, as the stream's dtype holds it, as each read weighs it.
    held = jnp.asarray(np.asarray(reads.previous_weight, stream), stream)
    last = tuple(point[index].astype(stream) for index in range(point.shape[0]))
    if lanes is not None:
        last += (module.loop_memory.read(lanes, weights).astype(stream),)
    entered = shifted_anchor + held * jnp.sum(point, axis=0).astype(stream)
    layers = module.loop_reads
    grouped = _grouped(module, reads, stack.keywords["train"], stack.keywords["decode"])
    if grouped and _spans(module, reads, span):
        spanning = _span_reads(module, reads, span, (shifted_anchor, *last), entered, weights)
        carried = stack(entered, span=span, prior_bank=spanning)
        return _write_offsets(module, reads, point, lanes, anchor, entered, carried.stream,
                              carried.state.written, weights)
    state = entered
    finished, written = [], []
    for start, end in reads.sub_blocks(span):
        opened = state
        sources = (shifted_anchor, *last, *finished)
        for layer in range(start, start + 1 if grouped else end):
            values = sources if layer == start else (*sources, state - opened)
            keys = loop_keys(module, reads, reads.source_slots(span, layer))
            departed = layers[layer - first](values, weights, keys)
            shifted, applied = shifted_input(state, departed)
            passed = _pass_read(module, reads, span, layer, (sources, opened, weights), applied)
            # A stack whose layers read no pass read (a DiT's, a U-Net's) is handed none.
            layered = stack if passed is None else functools.partial(stack, prior_bank=passed)
            state = unshifted_output(layered(shifted, span=(layer, layer + 1)), applied)
        if grouped:
            sites = layers[start + 1 - first:end - first]
            keys = loop_keys(module, reads, reads.source_slots(span, start + 1))
            bank = ReadBank.over(sources, opened, weights, start + 1, sites, keys,
                                 module.loop_mid_reads[start + 1 - first:end - first],
                                 differential=reads.differential_attention)
            state = stack(state, span=(start + 1, end), prior_bank=bank)
        finished.append(state - opened)
        written.append(_offset(state, opened))
    return _write_offsets(module, reads, point, lanes, anchor, entered, state, jnp.stack(written), weights)


def _pass_read(module, reads: ResidualReads, span: tuple[int, int], layer: int, read, applied
               ) -> PassRead | None:
    """What `layer` reads of its read beside its shifted input (`PassRead`): the shift `applied`, its
    feed-forward's read (`ResidualReads.sublayers`) of `read`'s sources and its sub-block's partial offset
    from the stream it opened at, under its row weights, as a read bank's layers take theirs (`ReadBank`),
    and whether its mixer differences against the stream before it (`differential_attention`); None where
    it reads none of it."""
    if not (reads.sublayers or reads.differential_attention):
        return None
    if not reads.sublayers:
        return PassRead(applied, differential=True)
    sources, opened, weights = read
    site = module.loop_mid_reads[layer - span[0]]
    tables = site.read_parameters(loop_keys(module, reads, reads.source_slots(span, layer, mid=True)))
    bank = ReadBank(sources, opened, jnp.asarray(weights, jnp.float32), LayerRows(tables), layer,
                    site.anchored, site.norm_eps, site.scaled)
    return PassRead(applied, bank, tables, reads.differential_attention)


def _write_offsets(module, reads, point, lanes, anchor, entered, state, offsets, weights):
    """The gate moves the point before the memory sees this evaluation's update."""
    if reads.step_gate:
        change = offsets - point
        gate = module.loop_step_gate(entered, jnp.sum(change, axis=0), weights)
        offsets = point + gate[None] * change
        state = (anchor + jnp.sum(offsets, axis=0).astype(anchor.dtype)).astype(state.dtype)
    else:
        state = state + (anchor - entered).astype(state.dtype)
    if reads.core_read:
        state = core_read(module, reads, anchor, point, offsets, state, weights)
    if lanes is not None:
        lanes = module.loop_memory.update(lanes, jnp.sum(offsets, axis=0), weights)
        return state, MemoryBank(offsets, lanes)
    return state, offsets


def _offset(state, opened) -> jax.Array:
    """A sub-block's offset, its end state less its start state, in at least float32."""
    wide = at_least_fp32(state.dtype)
    return state.astype(wide) - opened.astype(wide)


def _read_weights_at(reads: ResidualReads, tau, segments) -> jax.Array:
    """Time reads' weights over their knots at `tau`: a scalar's `[knots]`, a row's `[B]` as `[B, 1, knots]`,
    or each packed example's `[B, slots]` at its tokens' `segments` `[B, S]` (a token's slot its document's
    number) as `[B, S, knots]`, so no read's parameters are formed a token before the read. A token's time
    is its slot's selected by a one-hot over the row's few slots, exact and local to its row: no gather,
    which a partitioner lowers to an all-to-all where the times and the tokens are placed apart. The times in
    at least float32, a wider time's own (a float64 twin's)."""
    if isinstance(tau, TimedStep):
        # A shortcut already names tokens. Give row coordinates a singleton token
        # axis before broadcasting a row time against a token step or vice versa.
        def token(value):
            value = jnp.asarray(value)
            return value[:, None] if value.ndim == 1 else value
        return reads.row_weights(tau=token(tau.tau), step=token(tau.step))
    tau = jnp.asarray(tau)
    tau = tau.astype(at_least_fp32(tau.dtype) if jnp.issubdtype(tau.dtype, jnp.floating) else jnp.float32)
    if tau.ndim == 2:
        if segments is None:
            raise ValueError("a time a packed example reads at its tokens' documents, which this call "
                             "numbers none of (its coordinates' segments)")
        tau = slot_values(tau, jnp.asarray(segments))
    weights = reads.row_weights(tau=tau)
    return weights[:, None] if weights.ndim == 2 and tau.ndim == 1 else weights


def slot_values(values: jax.Array, slots: jax.Array) -> jax.Array:
    """Each token's value of its row's few slots: `values` `[B, slots]` read at each token's slot `slots`
    `[B, *tokens]` (a packed token's document's number), `[B, *tokens]` in `values`' dtype, 0 at a slot past
    them. Selected exactly by a one-hot over the slots, not gathered: an index into a row read on every token,
    which a sharded batch's partitioner moves between devices as an all-to-all where a gather reads it."""
    laid = values.reshape(values.shape[0], *(1,) * (slots.ndim - 1), values.shape[1])
    own = slots.astype(jnp.int32)[..., None] == jnp.arange(values.shape[1], dtype=jnp.int32)
    return jnp.sum(jnp.where(own, laid, jnp.zeros((), values.dtype)), axis=-1).astype(values.dtype)


def token_times(tau, tokens: tuple[int, ...]) -> jax.Array:
    """A refined query's times `tau` a token, `[B, *tokens]` float32 (`tokens` the call's `(B, *tokens)`):
    as given, or a row's `[B]` or one scalar broadcast over its tokens."""
    tau = jnp.asarray(tau, jnp.float32)
    return jnp.broadcast_to(tau.reshape(tau.shape + (1,) * (len(tokens) - tau.ndim)), tokens)


def refined_point(first: jax.Array, last: jax.Array, at: jax.Array) -> jax.Array:
    """Z_τ = (1 - τ) X + τ Y, between a walk's first pass's offsets `first` (X) and its last estimate's `last`
    (Y), each `[blocks, B, *tokens, D]` (`[blocks, B, *tokens, M, D]` a multi-stream residual's), at the times
    `at` a token `[B, *tokens]`, both ends cut from the gradient: the point a refined query evaluates the
    block's field at (`refined`)."""
    first, last = jax.lax.stop_gradient(first), jax.lax.stop_gradient(last)
    tau = at.astype(first.dtype).reshape(1, *at.shape, *(1,) * (first.ndim - 1 - at.ndim))
    return first + tau * (last - first)


def refined(model, anchor, offsets, tau, *, segments=None, train: bool = False, **inputs):
    """Evaluate the residual block at the given offsets and time. The offsets carry
    a leading block dimension. Times may be global, per row, or per packed document.
    A training query reads the same placement as the pass that produced its anchor."""
    loop = model.loop
    refuse_refined(loop)
    reads = residual_reads(loop)
    assert reads is not None
    if model.provides:
        raise ValueError("a refined query runs the block alone, its layers reading no publication the "
                         "prelude left: a decoder whose layers publish keys, values or selections is refused")
    held = _block_reader(model, decode=False) if train else None

    def query(module, x, inputs, store, tau, segments):
        del store  # The block alone runs, reading no publication.
        point = offsets
        if held is not None:
            # Each offset has the same token placement as the anchor. Replicating it
            # like a scalar query time would copy the entire trajectory to every shard.
            spec = jax.typeof(x).sharding.spec
            placed = jax.sharding.PartitionSpec(None, *spec.partitions)
            point = jax.tree.map(lambda leaf: jax.sharding.reshard(leaf, placed), offsets)
        weights = _read_weights_at(reads, tau, segments)
        stack = functools.partial(module.stack, train=train, decode=False, kv_store=None, **inputs)
        written = _evaluated(module, reads, x, point, weights, loop.span(module.num_layers), stack)[1]
        return written if isinstance(point, MemoryBank) else bank_point(written)

    return _placed_passes(model, query, anchor, inputs, None, (tau, segments), held, train=train)


def refuse_unexiting_reads(loop: Loop, owner: str) -> None:
    """Refuse a loop `owner` does not run: its stack loops by residual reads alone (`ResidualReads`), exits
    at its last pass alone, reads its layers where they lie (no exits, exit gate or gathering) and reads its
    sources once a layer, which their attention reads as it is (no sublayers or differential attention)."""
    reads = residual_reads(loop)
    if reads is None:
        raise ValueError(f"{owner} loops its layers by residual reads (Loop(rule=ResidualReads(...)))")
    if loop.exiting or loop.gathered is True:
        raise ValueError(f"{owner}'s loop exits at its last pass alone and reads its layers where they lie: "
                         "no exits, exit_gate or gathered")
    if reads.sublayers or reads.differential_attention:
        raise ValueError(f"{owner}'s blocks read their loop's sources once a layer, which their attention "
                         "reads as it is: no sublayers or differential_attention")


def _exit_state(model, x, step: int, *, train: bool, decode: bool, store=None, ran=None, **inputs):
    """A loop's pass `step`'s exit state (from 0): its output, or the coda run on it in the pass's own
    cache (`exit_offset`), its layers reading the pass's publications (`store`, a copy). With `ran`
    (whether a count given per call ran a later pass), what its coda sows of its weights' use (`BY_CALL`)
    zero where none did, as a skipped pass's is (`sown_switch`), which its readers weigh by (`ROUTER_RAN`)."""
    loop, layers = model.loop, model.num_layers
    _, end = loop.span(layers)
    if end == layers:
        return x
    view = PassView(exit_offset(loop, layers, step), end, layers - end)

    def pass_coda(module, x):
        return _part(module, x, span=(end, layers), train=train, decode=decode,
                     kv_store=None if store is None else dict(store), **inputs)

    sown = () if ran is None else tuple(name for name in BY_CALL if model.is_mutable_collection(name))
    if sown:
        # Inside the pass's view each collection holds what this coda sows alone (`PassView.inside`).
        def unpublished(variables):
            return jax.tree.map(lambda leaf: jnp.where(ran, leaf, jnp.zeros_like(leaf)), variables)
        pass_coda = nn.map_variables(pass_coda, sown, mutable=True, trans_out_fn=unpublished)

    coda = nn.map_variables(pass_coda, mapped_collections=WRITTEN, trans_in_fn=view.inside,
                            trans_out_fn=view.outside, mutable=True)
    return coda(model, x)


def _coda_reads_block(model, span: tuple[int, int] | None = None) -> bool:
    """Whether a layer after a loop's block reads what a layer of the block publishes (`kv_store`): a
    sharing layer after it whose provider (`kv_sharing`) lies in the block, or a layer after it reading a key
    whose last writer before it, from the block's start, lies in the block (`MixerBase.publications`: CSA2's
    Reindex reading the entries a Full layer wrote, a Reuse layer the selection a Reindex layer wrote).
    Its coda then reads the last pass's publications, as the unlooped stack's reads its provider's
    (`_Passes.fixed` traces that pass unrolled); a coda reading none, or only what it writes itself, drops
    them across the passes' scan."""
    if not model.provides:
        # No layer publishes, so no coda reads a publication (a DiT's blocks, a U-Net's transformers).
        return False
    # The block `span`, else the loop's last (`Loop.schedule`).
    first, end = span if span is not None else model.loop.schedule(model.num_layers)[-1]
    specs, providers = model.specs, model.kv_sharing
    if any(first <= providers.get(layer, -1) < end for layer in range(end, model.num_layers)):
        return True
    written: dict[str, int] = {}
    for layer in range(first, model.num_layers):
        mixer = specs[layer].kind.mixer or model.mixer
        reads, writes = (frozenset(), frozenset()) if mixer is None else mixer.publications(
            kv_shared=specs[layer].kv_shared)
        if layer >= end and any(first <= written.get(key, -1) < end for key in reads):
            return True
        written.update(dict.fromkeys(writes, layer))
    return False


def _entered(model, x, bank, injected, *, stop: bool, normed=None, theta=None):
    """A loop's later pass's input and the bank it reads: under `messages` the block's input and the bank
    the pass before left, which the cut stops (`_passed`); under residual reads the block's input and the
    offsets the pass before left with the pass's weights (`_read_pass`); else the pass before's state
    (`_preamble`)."""
    loop = model.loop
    if loop.messages is not None:
        return injected, _stopped(bank, stop)
    if residual_reads(loop) is not None:
        # The block's input, and the point it reads (the offsets the pass before left, cut where the cut
        # stops them) with the pass's weights over its reads' rows (`_read_pass`).
        return injected, (_stopped(bank, stop), theta)
    return _preamble(model, loop, x, injected, stop=stop, normed=normed, theta=theta), None


def _part(model, x, *, decode: bool, **stack):
    """`model.stack(x, decode=decode, **stack)`, one part of a looped decoder's walk (its prelude, a pass of a
    block, its coda after the last pass or a pass's exit, a piece of a walk run piece by piece), its like
    layers one scan and a period of unlike layers repeated (a hybrid's) one scan of its period where the run
    names no layer scan (`decoder_stages.LOOPED`): unrolled, a looped decoder's step traced, lowered and
    compiled every layer of every part, and of every pass again (rows 16223, 16551). Decode keeps its layers
    apart."""
    from .decoder_stages import LOOPED

    with contextlib.nullcontext() if decode else _records.scoped(LOOPED, value=True):
        return model.stack(x, decode=decode, **stack)


def run_loop(model, x, *, train: bool, decode: bool, passes=None, driven: Driven | None = None,
             refining=None, piece: LoopPiece | None = None, **inputs):
    """Run the prelude, the loop's scheduled blocks and the coda. A dynamic pass
    count selects iterations of one program, shared by all devices. Inference may
    instead run one piece at a time so the caller can stop individual rows.

    The walk publishes intermediate exits when requested. A refinement time
    known in advance asks the last pass to publish its field estimate too.
    Queries that depend on the scored exits read the same matrices later. Each part runs as `_part`."""
    loop = model.loop
    if loop is None and passes is not None:
        raise ValueError("a count of passes is given a model that loops none of its layers")
    if piece is not None:
        if train or decode or passes is not None or refining is not None:
            raise ValueError("a loop's pieces run an inference call's every pass, one call each: no training "
                             "step, decode, count or refined query")
        return _piece(model, x, piece, driven, inputs)
    if refining is not None:
        _refuse_refining(model, decode=decode, driven=driven)
    if loop is not None and not loop.walk.latest and passes is not None:
        raise ValueError(f"the {loop.sampler!r} sampler walks every evaluation its steps plan "
                         "(`pass_rules.evaluation_plan`), which a count given per call would cut short")
    if loop is None:
        return model.stack(x, train=train, decode=decode, **inputs)
    if passes is not None:
        _refuse_count(model, decode=decode)
    if loop.blocks is not None and (decode or driven is not None):
        raise ValueError("a loop over several blocks runs uncached and its blocks' own passes: a decode "
                         "cache keeps one block's passes (`pass_entries`), and a caller drives one block's")
    if (loop.exit_threshold is not None and loop.exit_at == "block" and loop.steps > 1
            and _coda_reads_block(model)):
        raise ValueError("a gate on the block's output runs the coda once over its tokens' exiting states, "
                         "each exiting pass's publications its own: a coda reading the block's exits at the "
                         "coda (Loop.exit_at='coda')")
    valid = None if (metadata := inputs.get('attention_metadata')) is None else metadata.valid
    layers, gathered = model.num_layers, _block_reader(model, decode=decode)
    # The publications (`kv_store`) every part enters with: the layers before a block write theirs into it,
    # and a block's last pass leaves the store every part after it reads (`_passed`): a provider's lifetime
    # its part's and every part after it.
    left, end = {} if model.provides else None, 0
    exited, stopped = [], None
    for index, (first, following) in enumerate(loop.schedule(layers)):
        if end < first:
            x = _part(model, x, span=(end, first), train=train, decode=decode, kv_store=left, **inputs)
        end = following

        def every_pass(module, x, inputs, prelude, passes, refining, span=(first, end), index=index):
            # The block's passes, first and later, what each exits, the publications the last leaves, and
            # where the passes stopped, what the stop left; each block's later passes keep their collections
            # apart from every other's (`pass_offset`).
            run = _Passes(module, train=train, decode=decode, inputs=inputs, prelude=prelude, driven=driven,
                          refining=refining, repeated=span, block=index, gathered=gathered is not None)
            x = run.ran(module, x, passes)
            return x, run.exited, run.left, run.stopped, run.first_exit

        x, exited, held, stopped, first_exit = _placed_passes(
            model, every_pass, x, inputs, left, (passes, refining), gathered, train=train)
        if first_exit is not None:
            # The first pass's exit, outside the passes and their gathered region, over the publications
            # it left where the coda reads the block's, else the prelude's (`first_exit_apart`).
            state, published = first_exit
            _first_exit(model, state, left if published is None else published, passes=passes, train=train,
                        **inputs)
        left = left if held is None else dict(held)
        if loop.reinject and driven is None:
            x = model.norm(x)
    if loop.exit_gate and loop.exit_at == "block":
        # The last pass's gate reads its block output as every earlier pass's does (`gate_logit`).
        _final_gate(model, model.exit_states(x), valid)
    # A collecting call runs every pass, whatever its threshold.
    threshold = None if model.is_mutable_collection(EXITS) else loop.exit_threshold

    def handed_on(x):
        # Each token's stopping pass's state where the passes stopped (`stopped_on`), else under a threshold
        # its exiting pass's, chosen among every pass's exits (`_handed_on`).
        if stopped is not None:
            return stopped_on(model, stopped, x)
        assert threshold is not None, "a state is handed on by a stop or a threshold"
        return _handed_on(model, exited, x, threshold)
    handing = stopped is not None or threshold is not None
    # A threshold on a gate reading the block's output hands on block states, the coda run once on them
    # (`_Passes.selects_block`).
    at_block = loop.exit_at == "block"
    if handing and at_block:
        x = handed_on(x)
    if end < layers:
        x = _part(model, x, span=(end, layers), train=train, decode=decode,
                  kv_store=None if left is None else dict(left), **inputs)
    if loop.exit_gate and loop.exit_at == "coda":
        _final_gate(model, model.exit_states(x), valid)
    if not handing or at_block:
        return x
    return handed_on(x)


class PassCarry(NamedTuple):
    """A loop's walk between two of its passes, which a caller running them one call each hands from one
    piece to the next (`LoopPiece`): the block's state `x`; its bank (a residual-read loop's offsets, a
    message loop's summaries, a driven loop's carry; None where it keeps none); the block's input
    `injected`; the publications the layers before the block left, every pass's (`store`), and those the
    last pass left, the coda's (`left`), None where its layers publish none; a residual-read loop's first
    pass's offsets (`first`, None for any other loop)."""

    x: jax.Array
    bank: Any
    injected: jax.Array
    store: dict | None
    left: dict | None
    first: jax.Array | MemoryBank | None


@dataclasses.dataclass(frozen=True)
class LoopPiece:
    """One piece of an inference call's loop, a program of its own whose passes a caller drives between
    them (`run_loop`'s `piece`), each piece's boundary a pass's, so a call of any count of passes, or one
    that stops some rows after a pass and runs the rest on (a scorer's confidence exit), runs the same
    compiled pieces, each a pass's size: `opened`, block `block`'s first pass (`Loop.schedule`) after the
    layers before it, from the stack's input for the first block, else from `carry`, the block before's
    walk; `later`, block `block`'s later pass `step` (an int32 the same on every device, 1 the second) from
    `carry`; each its `PassCarry`; `closed`, the layers after the last block from `carry`, the state the
    stack hands on. A loop walked fixed alone (no threshold, shared cache or other sampler)."""

    kind: Literal["opened", "later", "closed"]
    carry: PassCarry | None = None
    step: jax.Array | None = None
    block: int = 0


def walks_fixed(loop: Loop) -> bool:
    """Whether an inference call's passes of `loop` may walk in pieces (`LoopPiece`): fixed, every pass of
    every block run. No shared cache, no sampler but the fixed walk, and no exit threshold, which stops the
    passes at a gate, a rule a caller's own stop would race; a gate under none weighs no inference's pass,
    which runs as the loop's last does."""
    sampled = residual_reads(loop) is not None and not loop.walk.latest
    return not (loop.exit_threshold is not None or loop.shared_cache or sampled)


def _piece(model, x, piece: LoopPiece, driven: Driven | None, inputs: dict):
    """`run_loop`'s piece `piece` of `model`'s loop over the call's `inputs` (`LoopPiece`): from `x`, the
    stack's input, the first block's first pass's `PassCarry`; else from the piece's carry, a block's first
    or later pass's, or the coda's state; as `run_loop` runs them, block after block."""
    loop = model.loop
    if not walks_fixed(loop):
        raise ValueError("a loop's pieces walk fixed, every pass run: no exit threshold, shared cache or "
                         "other sampler")
    if loop.blocks is not None and driven is not None:
        raise ValueError("a caller drives one block's passes, and this loop runs several")
    layers, schedule, held = model.num_layers, loop.schedule(model.num_layers), piece.carry
    first, end = schedule[piece.block] if piece.kind != "closed" else schedule[-1]
    if piece.kind == "opened":
        if piece.block == 0:
            start, store = 0, {} if model.provides else None
        else:
            assert held is not None, "a later block opens from the block before's walk"
            # The block before's state, normed where the loop reinjects, and the publications its last pass
            # left the layers after it (`run_loop`'s `left`).
            start, store = schedule[piece.block - 1][1], held.store if held.left is None else dict(held.left)
            x = model.norm(held.x) if loop.reinject and driven is None else held.x
        if start < first:
            x = _part(model, x, span=(start, first), train=False, decode=False, kv_store=store, **inputs)
        run = _Passes(model, train=False, decode=False, inputs=inputs, prelude=store, driven=driven,
                      refining=None, repeated=(first, end), block=piece.block)
        x, bank = run.opened(model, x)
        assert run.injected is not None, "a first pass reads the block's input"
        return PassCarry(x, bank, run.injected, store, run.left, run.first_offsets)
    assert held is not None, "a later pass and the coda run from a carry"
    if piece.kind == "later":
        run = _Passes(model, train=False, decode=False, inputs=inputs, prelude=held.store, driven=driven,
                      refining=None, repeated=(first, end), block=piece.block)
        run.injected, run.first_offsets = held.injected, held.first
        x, bank, left = run.later_at(model, held.x, held.bank, piece.step)
        return held._replace(x=x, bank=bank, left=left)
    x = model.norm(held.x) if loop.reinject and driven is None else held.x
    if end < layers:
        left = held.store if held.left is None else held.left
        x = _part(model, x, span=(end, layers), train=False, decode=False,
                  kv_store=None if left is None else dict(left), **inputs)
    return x


def _refuse_count(model, *, decode: bool) -> None:
    """Refuse a count of passes given per call (`run_loop`'s `passes`) where its one scan of every pass the
    loop allows cannot run them (`_Passes.counted_step`)."""
    loop = model.loop
    if loop.euler:
        raise ValueError("an Euler loop moves its state by a share of its steps every pass (`Loop.euler`), "
                         "which fewer passes given per call would leave short of the block's output")
    # A shared cache is a cached call's: an uncached call's passes keep none.
    if decode or loop.exit_threshold is not None or loop.blocks is not None:
        raise ValueError("a loop runs a count of passes given per call uncached, over one block: not in "
                         "decode, under an exit threshold or several blocks")
    if model.block_draft is not None and model.is_mutable_collection('prediction_inputs'):
        raise ValueError("a count of passes given per call skips visits a block drafter's taps name in the "
                         "loop's order (`CausalTransformer.visits`): record its context over every pass")
    if captures_any_method(model):
        raise ValueError("a count of passes given per call runs every pass under one scan, which stacks no "
                         "method's non-array return: capture the modules' calls (capture_intermediates=True)")
    if _coda_reads_block(model):
        raise ValueError("a count of passes given per call runs its passes under one scan, which leaves no "
                         "publication of its last pass for the layers after the block, which read one")


def _refuse_refining(model, *, decode: bool, driven: Driven | None) -> None:
    """Refuse a forward's refined query (`run_loop`'s `refining`) of a loop that answers none
    (`answers_refined`), or outside a call of its one block's own passes that sows it."""
    refuse_refined(model.loop)
    if decode or driven is not None or model.loop.blocks is not None or model.provides:
        raise ValueError("a forward's refined query runs the one block's own passes, its layers reading no "
                         "publication: not in decode, under driven passes, a loop of blocks or a decoder "
                         "whose layers publish keys, values or selections")
    if not model.is_initializing() and not model.is_mutable_collection(REFINEMENT):
        raise ValueError("a forward's refined query sows its estimate into REFINEMENT, which the call opens "
                         "none of (mutable=[REFINEMENT])")


def _final_gate(model, states: jax.Array, valid: jax.Array | None) -> None:
    """The last pass's exit-gate logit of its normed exit `states` (`gate_logit`, pooled and placed as every
    earlier pass's), sown into `exits` after theirs."""
    logit = gate_logit(model, states, valid)
    if not model.is_initializing():
        model.sow(EXITS, 'logits', logit)


@contextlib.contextmanager
def planned_gathering(gathered: bool = True) -> Iterator[None]:
    """Trace the step inside with every looped decoder's block read gathered once as its loop's own `gathered`
    reads it (`loop_gathers`), or not: a plan's choice (`dew.training.planning.Rung.loop_gathered`), keyed on
    as `dew._cache.LOOP_GATHERED` is, so a program traced one way is never run the other."""
    with _cache.LOOP_GATHERED(new_value=gathered):
        yield


def loop_gathers(loop: Loop, planned: bool | None = None) -> bool:
    """Whether a training step's passes of `loop` read its block gathered: as the loop states
    (`Loop.gathered`), or as the step's plan chose (`planned_gathering`)."""
    if loop.gathered == "sharded":
        return False
    return loop.gathered is True or (bool(_cache.LOOP_GATHERED.value) if planned is None else planned)


def first_exit_apart(loop: Loop) -> bool:
    """Whether a call that keeps no cache runs `loop`'s first pass's exit once after its passes, outside them
    (`run_loop`, `_first_exit`): the one earlier exit it scores (`Loop.exits` of `(0,)`, a loss weighing
    its first pass beside its last), which reads the state the first pass left before any later one runs.
    Its coda and final norm then ride none of the later passes' programs, which run as one run alike in
    their exits (`_Passes.exit_runs`: a count's held passes and window, `loop_window.cut_window`), nor their
    gathered region (`gathered_span`, `gathered_reads`). One block's loop of later passes."""
    return loop.exits == (0,) and loop.blocks is None and loop.steps > 1


def _exits_inside(loop: Loop) -> bool:
    """Whether a pass of `loop` before the last exits inside the passes (`Loop.exiting`): every exit but a
    first pass's run after them (`first_exit_apart`)."""
    return loop.exiting and not first_exit_apart(loop)


def _first_exit(model, x, store, *, passes, train: bool, **inputs) -> None:
    """The first pass's exit run once after the passes (`first_exit_apart`), from its state `x` over the
    publications `store` (its own where the coda reads the block's, else the prelude's): its coda in its own
    collections (`_exit_state`) and its normed state sown as an exit inside the passes sows its own
    (`_Passes.sown`). Cut from the block's gradient where the cut stops it (`Loop.backprop_steps` of fewer
    passes than run, a pass at or before the cut exiting stopped: `_Passes.fixed`, `counted_branch`), its
    coda and norm still trained by it. Under a count given per call (`passes`), an exit where the count runs a
    later pass, sown beside whether it did (`ran`, `_sown_exits`), its state zero and what its coda sows of
    its weights' use zero where none ran, as a skipped pass's are."""
    loop = model.loop
    count = loop.steps if passes is None else passes
    ran = None if passes is None else passes > 1
    stop = loop.backprop_steps is not None and count > loop.backprop_steps
    leaving = _exit_state(model, _stopped(x, stop), 0, train=train, decode=False, store=store, ran=ran,
                          **inputs)
    output = model.exit_states(leaving)
    if ran is not None:
        output = jnp.where(ran, output, jnp.zeros_like(output))
    if not model.is_initializing():
        model.sow(EXITS, 'states', model.head_states(output))
        if ran is not None:
            model.sow(EXITS, 'ran', ran)


def gathered_span(loop: Loop, num_layers: int) -> tuple[int, int]:
    """The layers `[first, end)` a gathered loop's passes run over a stack of `num_layers` (`Loop.span`):
    its block's, and the coda's where a pass exits through it inside the passes (`_exits_inside`)."""
    first, end = loop.span(num_layers)
    return first, num_layers if _exits_inside(loop) else end


def gathered_passes(model, variables: Mapping[str, Mapping], mesh, *,
                    planned: bool | None = None) -> tuple[int, int] | None:
    """The same span serves a training window, the walk and its deferred queries."""
    if not isinstance(model, LoopGathering) or not isinstance(model, Looped):
        return None
    loop = model.loop
    if loop is None or loop.blocks is not None or not loop_gathers(loop, planned):
        return None
    span = model.gathered_span()
    return span if gatherable(loop, variables, span, mesh.shape.get(FSDP_AXIS, 1)) else None


def gathered_reads(loop: Loop, span: tuple[int, int], path: tuple[str, ...]) -> bool:
    """The planner and all passes use the same layer span. Exits inside the passes (`_exits_inside`) also
    need the coda and decoder-level parameters. Other passes need only their own
    reads, norms and gates outside the named layers."""
    runs = group_layers(path[0]) if path else None
    if runs is not None:
        return span[0] <= runs.start and runs.stop <= span[1]
    own = path[0] if path else ""
    if _read_leaf(loop, own):
        return True
    return _exits_inside(loop) or (loop.implicit and (own == "loop_theta" or (
        loop.rule is not None and own.startswith("loop_rule_")))) or (
        own == "norm" and (loop.step_norm or loop.reinject or loop.exit_gate)) or (
        own == "early_exit_gate" and loop.exit_gate)


def _read_leaf(loop: Loop, own: str) -> bool:
    """Whether the decoder's own subtree `own` is a residual read's (`read_modules`: `loop_read_<layer>`,
    `loop_shift`, the core read and the keys of its reads' sources)."""
    return residual_reads(loop) is not None and (
        own.startswith("loop_read_") or own in ("loop_shift", "loop_step_gate", "loop_memory", "loop_keys",
                                                "loop_core_read", "loop_core_keys"))


def summed_reads(loop: Loop, span: tuple[int, int], path: tuple[str, ...], ndim: int) -> bool:
    """Only matrices accumulate gradients across passes, each read by a product beside the pass's tokens.
    Read parameters stay replicated, and so do a looped router's leaves a later pass reads with its own
    weights alone (a plain loop's `Loop.router_weights`, `moe.pass_weighed`): a product of no operand the
    axes split, which JAX types no reduced operand of (`sharding.gathered_over`)."""
    weighed = loop.router_deltas and residual_reads(loop) is None and pass_weighed(path)
    return (ndim >= 2 and gathered_reads(loop, span, path) and not _read_leaf(loop, path[0] if path else "")
            and not weighed)


_READS: collections.OrderedDict = collections.OrderedDict()
"""`read_dtypes`' findings (`dew._cache.holding`) by the trace they were read off: its decoder, the
matrices' paths and types, the pass's input, inputs and publications, its random streams and collections,
the span, the step's mode and the trace's states (`dew._cache.trace_states`)."""


class PassReads(NamedTuple):
    """How a gathered pass reads the matrices its region sums (`read_dtypes`): the narrower dtype every read
    of one computes it in, by its path, where every read narrows it to one; and the paths of those a value of
    the pass's own rows meets outside a product (`programs.mixed_reads`), whose copies are held whole, not
    reduced (`sharding.gathered_over`)."""

    dtypes: Mapping[tuple[str, ...], np.dtype]
    mixed: frozenset[tuple[str, ...]]


def read_dtypes(model, x, inputs: Mapping, *, span: tuple[int, int], train: bool, store: Mapping | None
                ) -> PassReads:
    """How a gathered region reads each matrix it sums (`summed_reads`, `PassReads`): read off one pass of the
    gathered span traced apart, its matrices, its input and the publications the prelude left (`store`),
    whose layers read them as every pass does, its inputs (`_one_pass`), under the collections the caller
    may write. A read computing with one as stored keeps it so: a router's fp32 kernel, a low-precision
    recipe's, a mixer built at a dtype of its own. Held per trace (`_READS`): a step traced again (a plan's
    next rung) reads its passes' matrices as before and traces no second pass. A matrix the caller hands a
    copy of (`GATHERED_COPY`) is read as handed (`_gathered_params`), so none is read here, and a region
    handed every one traces no pass (row 16599)."""
    params = model.variables.get('params', {})
    handed = {path for path, _ in _named_leaves(model.variables.get(GATHERED_COPY, {}))}
    summed = [(path, raw) for where, value in jax.tree_util.tree_leaves_with_path(
                  params, is_leaf=lambda value: isinstance(value, meta.AxisMetadata))
              if summed_reads(model.loop, span, path := parameter_path(where), (raw := unboxed(value)).ndim)
              and path not in handed and jnp.issubdtype(raw.dtype, jnp.floating)
              and not model.reads_in_place(path, raw.ndim)]
    if not summed:
        return PassReads({}, frozenset())
    unbound = model.clone(parent=None)
    held = None if store is None else dict(store)
    rngs = {name: jax.random.key(0) for name in model.scope.rngs}

    def typed(tree) -> tuple:
        leaves, structure = jax.tree.flatten(tree)
        return structure, tuple(jax.typeof(leaf) if isinstance(leaf, jax.Array | np.ndarray) else leaf
                                for leaf in leaves)

    # The collections the pass may write, as a key: a filter's names in order, any other filter as written.
    mutable = model.scope.mutable
    writable = repr(sorted(mutable) if isinstance(mutable, list | tuple | set | frozenset) else mutable)
    key = (repr(unbound), tuple((path, jax.typeof(raw)) for path, raw in summed), typed(x), typed(inputs),
           typed(held), tuple(sorted(rngs)), tuple(sorted(model.variables)), writable, span, train,
           _cache.trace_states())

    def made() -> PassReads:
        paths = [path for path, _ in summed]
        # The pass's rows, its inputs and the publications it reads, the program's inputs beside its matrices.
        leaves, structure = jax.tree.flatten((x, inputs, held))
        rows = [index for index, leaf in enumerate(leaves) if isinstance(leaf, jax.Array | np.ndarray)]

        def one_pass(matrices, given):
            tree = {**flatten_dict(nn.unbox(params)), **dict(zip(paths, matrices, strict=True))}
            handed = list(leaves)
            for index, value in zip(rows, given, strict=True):
                handed[index] = value
            entering, read, published = jax.tree.unflatten(structure, handed)
            out = unbound.apply(
                {**model.variables, 'params': unflatten_dict(tree)}, entering, method=_one_pass, span=span,
                train=train, inputs=read, store=None if published is None else dict(published),
                mutable=mutable, rngs=rngs)
            # What the pass computes and the collections it makes: a collection it was handed comes back
            # whole, its matrices unchanged, which is no read of them.
            out, written = out if mutable is not False else (out, {})
            return out, {name: value for name, value in written.items() if name not in model.variables}

        traced = jax.make_jaxpr(one_pass)([jax.ShapeDtypeStruct(raw.shape, raw.dtype) for _, raw in summed],
                                          [jax.ShapeDtypeStruct(leaves[index].shape, leaves[index].dtype)
                                           for index in rows])
        matrices, given = traced.jaxpr.invars[:len(summed)], traced.jaxpr.invars[len(summed):]
        narrowed = programs.narrow_reads(traced.jaxpr, matrices)
        mixed = programs.mixed_reads(traced.jaxpr, matrices, given)
        dtypes = {path: dtype for path, dtype in zip(paths, narrowed, strict=True) if dtype is not None}
        return PassReads(dtypes, frozenset(path for path, met in zip(paths, mixed, strict=True) if met))

    return _cache.holding(_READS, key, made, 64)


def _one_pass(module, x, *, span: tuple[int, int], train: bool, inputs: Mapping, store: dict | None):
    """One pass of the gathered span `[first, end)` over its input `x` (`read_dtypes`), its layers reading the
    publications `store` holds: the block as its first pass runs it, the coda after it where every pass
    exits through it."""
    return module.stack(x, span=span, train=train, decode=False, kv_store=store, **inputs)


def handed_copy(leaf: jax.Array, axes: Collection[str],
                mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh, *, spec=None) -> jax.Array:
    """Hand each shard its own whole matrix. The leading axis partitions the copies
    and their partial gradients, which the caller reduces once after the last read."""
    stacked = stacked_axes(mesh, axes)
    placement = jax.sharding.PartitionSpec(stacked)
    if spec is not None:
        # A query differentiates the gather. Its transpose must scatter partial sums
        # back to the original shards. A window folds them itself at commit.
        return on_shards(lambda local: local[None], placement, (leaf,), gathered={0: spec})
    count = math.prod(mesh.shape[name] for name in stacked)
    stacked_spec = jax.sharding.NamedSharding(mesh, placement)
    return jax.lax.with_sharding_constraint(jnp.broadcast_to(leaf[None], (count, *leaf.shape)), stacked_spec)


def gatherable(loop: Loop, variables: Mapping[str, Mapping], span: tuple[int, int], fsdp: int) -> bool:
    """Gather only over FSDP and only where the layers are held separately.
    A message projection mixes parameters with incompatible reduction placements."""
    return fsdp > 1 and loop.messages is None and not banked_runs(variables, span)


def banked_runs(variables: Mapping[str, Mapping], span: tuple[int, int]) -> tuple[str, ...]:
    """Find complete banks within a span. A bank sharing leaves with unstacked rows
    remains subject to the normal merge and overlap checks."""
    first, end = span
    runs = {(layers.start, len(layers)) for tree in variables.values() if isinstance(tree, Mapping)
            for name in tree if (layers := group_layers(str(name))) is not None
            and len(layers) > 1 and first <= layers.start and layers.stop <= end}
    return banked_collections(tuple(sorted(runs)), {name: tree for name, tree in variables.items()
                                                    if isinstance(tree, Mapping)})


def stream_axes(rules: LogicalAxisRules, *, token_shape: tuple[int, int] | None = None,
                mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None) -> tuple[str, ...]:
    """Token axes actually used, or every candidate including fallbacks for a shape-free budget."""
    if token_shape is not None:
        mesh = jax.sharding.get_abstract_mesh() if mesh is None else mesh
        used = spec_axes(logical_spec(RESIDUAL[:2], token_shape, rules=rules, mesh=mesh))
        return tuple(name for name in mesh.axis_names if name in used)
    candidates = (axis for name, axes in rules if name in RESIDUAL[:2] for axis in mesh_axes(axes))
    return tuple(dict.fromkeys(candidates))


def gathered_axes(token_axes: Collection[str]) -> frozenset[str]:
    """Accumulate across FSDP and every axis splitting a token dimension."""
    return frozenset({*token_axes, FSDP_AXIS})


def _named_leaves(tree):
    return ((parameter_path(path), value) for path, value in jax.tree_util.tree_leaves_with_path(tree))


def handed_copies(params, axes, mesh, keep: Callable[[tuple[str, ...], int], bool], *, scope=()) -> dict:
    """Stack the selected matrices at their paths beneath params."""
    layout, copies = placed_layout() if scope else None, {}
    for path, leaf in _named_leaves(unboxed(params)):
        if keep(path, leaf.ndim):
            keys = tuple(map(jax.tree_util.DictKey, (*scope, *path)))
            spec = None if layout is None else layout.leaf_spec(mesh, keys, leaf)
            copies[path] = handed_copy(leaf, axes, mesh, spec=spec)
    return unflatten_dict(copies)


def query_weights(model, variables, token_shape, *, component: str | None = None):
    """Reuse the window's trainable copies and gather the remaining layers once per query batch. A matrix
    gathered here is handed as a window hands it (`dew.training.narrow.forward_variables`): its compute
    copy, where the step holds one (`COPIES`), stacked beside it at its path, which the passes read
    (`_gathered_params`), so a copy at a handed path is always a stack."""
    if placed_layout() is None:
        return variables
    mesh = jax.sharding.get_abstract_mesh()
    source = variables if component is None else part(variables, component)
    if gathered_passes(model, source, mesh) is None:
        return variables
    axes = gathered_axes(stream_axes(axis_rules(), token_shape=token_shape, mesh=mesh))
    if splits_beside(mesh, axes):
        return variables

    def reads(path, rank):
        return group_layers(path[0]) is not None and model.summed_reads(path, rank)

    # Choose the storage layout before merging frozen and trainable leaves.
    prefix = () if component is None else (component,)
    roots = [root for root in ("params", FROZEN) if root in source]
    # A window's handed matrices come with their stacked copies; those of the trainable ones gathered here
    # are stacked from the step's copies, each laid out as its master.
    own = GATHERED_COPY not in source
    # Its paths read where the component is stored (`stored_at`), as the passes read them (`reads_in_place`).
    with stored_at(*prefix):
        block = thaw({root: handed_copies(source[root], axes, mesh, reads, scope=(root, *prefix))
                      for root in roots if root == FROZEN or own}).get("params")
        copied = (handed_copies(source[COPIES], axes, mesh, reads, scope=("params", *prefix))
                  if own and COPIES in source else {})
    # Read tables stay replicated across the walk and its later queries.
    tables: dict[tuple[str, ...], Any] = {
        (root, *prefix, name): constrained(unboxed(tree), jax.sharding.PartitionSpec())
        for root in roots for name, tree in source[root].items() if _read_leaf(model.loop, name)}
    if block:
        tables[GATHERED_COPY, *prefix] = block
    if copied:
        tables[COPIES, *prefix] = copied
    return merge(variables, unflatten_dict(tables))


class _Gathering(NamedTuple):
    """How a training step's gathered passes read their decoder's parameters (`_block_reader`): its layout
    placing each leaf, its mesh, the decoder's place, the decoder (`LoopGathering`) and the layers
    `[first, end)` they run."""

    layout: Any
    mesh: Any
    scope: tuple[str, ...]
    decoder: Any
    span: tuple[int, int]


def _block_reader(model, *, decode: bool) -> _Gathering | None:
    layout = placed_layout()
    if decode or model.is_initializing() or layout is None:
        return None
    mesh = jax.sharding.get_abstract_mesh()
    span = gathered_passes(model, model.variables, mesh)
    return None if span is None else _Gathering(layout, mesh, ('params', *model.scope.path), model, span)


def _placed_passes(model, every_pass: Callable, x, inputs: dict, store: Mapping | None, given: tuple,
                   gathered: _Gathering | None, *, train: bool):
    """`every_pass(module, x, inputs, store, *given)`, `store` the publications the layers before the block
    left (None for a refined query, whose block reads none). Read the same parameter placement in the walk,
    teacher and training query.
    The gathered region uses Explicit axes to keep each gradient local until all
    reads are complete. Restore mutable collections on the outer mesh. The block's like layers run as the
    run's layer scan has them, a scan carrying the copies' reduced placements as any other's."""
    if gathered is None:
        return every_pass(model, x, inputs, store, *given)
    reads = read_dtypes(model, x, inputs, span=gathered.span, train=train, store=store)
    whole = jax.sharding.PartitionSpec()
    mesh = jax.sharding.get_abstract_mesh()

    def held(module, x):
        rows = jax.sharding.PartitionSpec(*jax.typeof(x).sharding.spec.partitions[:2])

        def placed(value, *, published: bool):
            if not isinstance(value, jax.Array):
                return value
            # A publication's per-token arrays (a provider's keys, values and places) lie as the stream's
            # rows do, by which the layers reading them place their queries; every other read whole.
            tokens = published and value.shape[:2] == x.shape[:2]
            return jax.sharding.reshard(value, rows if tokens else whole)

        inside, rest = jax.tree.map(functools.partial(placed, published=False), (inputs, given))
        return every_pass(module, x, inside, jax.tree.map(functools.partial(placed, published=True), store),
                          *rest)

    def run_inside(x):
        placed = jax.typeof(x).sharding.spec.partitions[:x.ndim - 1]
        token_axes = spec_axes(jax.sharding.PartitionSpec(*placed))
        mapped = nn.map_variables(
            held, mapped_collections=True, init=False, mutable=True,
            trans_in_fn=functools.partial(_gathered_params, gathering=gathered, reads=reads,
                                          axes=gathered_axes(token_axes)),
            trans_out_fn=lambda variables: {
                name: tree if name == 'params' else typed_on(tree, mesh)
                for name, tree in variables.items()})
        return mapped(model, x)
    return explicit_over(run_inside, x)


def _gathered_params(variables: Mapping[str, Mapping], *, gathering: _Gathering, reads: PassReads,
                     axes: Collection[str]) -> dict:
    """Read the caller's copies where available, otherwise gather as the layout
    places each leaf. Unbox without restoring the original shard's constraints.
    A matrix gathers in the dtype every read of it computes it in where that is narrower (`reads`,
    `read_dtypes`: an expert bank, an attention or feed-forward kernel of a bf16 decoder), so only those
    bits move and the copy is what they read, its gradient still summed and reduce-scattered in its own
    (`sharding.gathered_over`); any other as it is stored, a router's fp32 kernel, which its gate reads in
    fp32, among them; a matrix a value of the pass's own rows meets outside a product (`PassReads.mixed`: a
    Mamba layer's `A_log`) whole, its uses' gradients reduced as an Auto axis reduces them. A handed copy is
    read as the caller made it: its gradient is its own; where the caller holds a compute copy of it at its
    path (`COPIES`), that copy is handed over beside it, which the passes' reads take
    (`dew.nn.copies.read_narrow`), and a matrix gathered for its summed reads gathers its copy alike; a leaf
    the region places otherwise drops its copy, and one it reads as stored keeps it."""
    layout, mesh, scope, decoder, span = gathering
    loop = decoder.loop
    handed = dict(_named_leaves(variables.get(GATHERED_COPY, {})))
    copies = dict(_named_leaves(variables.get(COPIES, {})))

    def leaf(where, value):
        keys = tuple(jax.tree_util.DictKey(key) for key in scope) + tuple(where)
        raw = unboxed(value)
        path = parameter_path(where)
        if decoder.reads_in_place(path, raw.ndim):
            # A table its layer looks rows up in, read where its rows lie (`LoopGathering.reads_in_place`).
            return raw
        summed = summed_reads(loop, span, path, raw.ndim)
        if path in handed and summed:
            if path in copies:
                copies[path] = handed_over(unboxed(copies[path]), axes)
            return handed_over(handed.pop(path), axes)
        replicated = GATHERED_COPY in variables and _read_leaf(loop, path[0])
        if not (replicated or gathered_reads(loop, span, path)):
            return raw
        # A leaf the region places anew is read as placed: its copy, placed as stored, is not, but where
        # gathered alike below.
        copy = copies.pop(path, None)
        if replicated:
            return jax.sharding.reshard(raw, jax.sharding.PartitionSpec())
        reduced = summed and path not in reads.mixed
        spec = layout.leaf_spec(mesh, keys, raw)
        if reduced and copy is not None:
            # The copy gathered as its master, gathered as stored, which each of the passes' reads takes
            # through the copy (`dew.nn.copies.read_narrow`): the master's gather is then read by no forward,
            # and its transpose reduce-scatters the passes' widened sum once.
            copies[path] = gathered_over(unboxed(copy), spec, axes)
            return gathered_over(raw, spec, axes, reduced=True)
        # A matrix gathered in the narrower dtype its reads compute it in is narrowed where a copy of it
        # would be read (`sharding.narrowly`'s cast, under `NARROW_READ`), so a step's plan gives it one.
        return gathered_over(raw, spec, axes, reduced=reduced,
                             dtype=reads.dtypes.get(path) if reduced else None)

    params = jax.tree_util.tree_map_with_path(leaf, variables.get('params', {}),
                                              is_leaf=lambda value: isinstance(value, meta.AxisMetadata))
    if unread := sorted(handed):
        raise ValueError(f"a handed copy is a matrix's the gathered passes sum (`summed_reads`), not "
                         f"{'/'.join(unread[0])}'s")
    # The handed copies read into the parameters, the region holds none of them: a scan of the passes'
    # layers stacks every collection they are handed (`decoder_stages.scanned`), the copies typed on the mesh
    # outside the region among them, which no stack of the region's joins.
    held = {name: tree for name, tree in variables.items() if name != GATHERED_COPY}
    return {**held, 'params': params, **({COPIES: unflatten_dict(copies)} if COPIES in variables else {})}


@dataclasses.dataclass
class _Passes:
    """A loop's later passes over a model's stack (`run_loop`): traced one by one (`unrolled`), under one
    scan (`scanned`), or under one scan of every pass the loop's `steps` allow, each pass run where a count
    given per call reaches it (`counted_step`). What each exits (`Loop.exiting`) leaves as the scan's outputs,
    sown after it in pass order (`_sown_exits`), and kept for an exit threshold's choice (`exited`)."""

    model: nn.Module
    train: bool
    decode: bool
    inputs: dict
    prelude: dict | None = None
    """The prelude's publications every pass enters with (`_passed`), None where no layer publishes."""
    injected: jax.Array | None = None
    exited: list = dataclasses.field(default_factory=list)
    left: dict | None = None
    """The publications the last pass traced unrolled left, its exit's and the coda's to read."""
    repeated: tuple[int, int] | None = None
    """The block the passes repeat, the loop's one (`Loop.span`) where None (`span`)."""
    block: int = 0
    """The block's place among the loop's (`Loop.schedule`), which its later passes' collections follow
    (`pass_offset`)."""
    stopped: Stopped | None = None
    """What the stop its passes ran under left (`stopping`), None where they ran every pass."""
    draws: bool = False
    """Whether the block's first pass drew from a stream of the call's (`ran`, `_draws`), which every later
    pass then draws from too."""
    driven: Driven | None = None
    """A caller's own passes (`Loop.drive`), run in place of the block's, each later one traced alone."""
    first_offsets: jax.Array | MemoryBank | None = None
    """A residual-read loop's first pass's sub-blocks' offsets (`_read_pass`), which a sampler reads beside
    each estimate and the walk's ends sow (`REFINEMENT`, a loop answering a refined query alone:
    `answers_refined`); None for any other loop."""
    refining: jax.Array | None = None
    """The times of the refined query the call asks after the walk (`run_loop`'s, `queried`), None where it
    asks none."""
    mid_step: int | jax.Array | None = None
    mid: jax.Array | MemoryBank | None = None
    estimates: list | None = None
    """Every later pass's estimate of a walk from the last estimate whose ends are sown, in pass order, each
    a chunk of passes `[n, ...]` cut from the gradient (`REFINEMENT`'s `estimates`); None where none is
    collected."""
    gathered: bool = False
    """Whether the passes read their block gathered (`_placed_passes`): each matrix's gradient every device's
    partial sum, reduced once after them, so no reduction lies in a pass's backward for a switch to hold
    inside their loop (`loop_window.window_passes`)."""
    first_exit: tuple | None = None
    """Under `exits_apart`, what the first pass's exit reads, which `run_loop` runs after the passes
    (`_first_exit`): the first pass's state, and the publications it left where the coda reads the block's
    (`_coda_reads_block`), else None."""
    exits_apart: bool = dataclasses.field(init=False)
    """Whether the first pass's exit, the one earlier exit, runs after the passes (`first_exit_apart`): a call
    that keeps no cache, whose exit's cache entries a decode writes in pass order."""
    exiting: bool = dataclasses.field(init=False)
    """Whether a pass before the last exits inside the passes (`Loop.exiting`, but an exit run apart)."""
    span: tuple[int, int] = dataclasses.field(init=False)
    """The block the passes repeat (`repeated`)."""
    shared: SharedPassView | None = dataclasses.field(init=False)
    """Under `shared_cache`, the view every pass's cache is read through: the first's, the scan's and the
    last's alike (`SharedPassView`)."""
    run_block: Callable = dataclasses.field(init=False)
    """One pass of the block (`_passed`), checkpointed under `remat` outside decode."""

    exit_outputs: bool = dataclasses.field(init=False)
    """Whether a scanned pass's exit leaves its normed output: where the exits are sown or chosen by a
    threshold, or the gate's parameters made (`_sown_exits`)."""
    exit_states: bool = dataclasses.field(init=False)
    """Whether a scanned pass's exit leaves its exit state: where a threshold chooses among them
    (`_handed_on`), the only reader of the state itself."""
    gates_block: bool = dataclasses.field(init=False)
    """Whether the gate reads each pass's block output, normed, not its coda's (`Loop.exit_at='block'`)."""
    stops: bool = dataclasses.field(init=False)
    """Whether the passes stop where every real token has stopped (`stopping`)."""
    halt: RowStop | None = dataclasses.field(init=False)
    """The stop the passes run under where they stop (`stops`): the call's own, or under an exit threshold its
    gate's (`_gate_stop`)."""
    compacts: bool = dataclasses.field(init=False)
    """Whether a stopping pass runs over the rows still looping alone where its call allows (`compactable`,
    `compacted`)."""

    def __post_init__(self):
        model, loop = self.model, self.loop
        self.span = loop.span(model.num_layers) if self.repeated is None else self.repeated
        self.shared = SharedPassView(self.span) if loop.shared_cache else None
        self.exits_apart = first_exit_apart(loop) and not self.decode
        self.exiting = loop.exiting and not self.exits_apart
        # A pass recomputed whole whatever the rung (`fixed_remat`).
        self.run_block = (nn.remat(fixed_remat(self.pass_block)) if loop.remat and not self.decode
                          else self.pass_block)
        self.exit_states = (self.exiting and loop.exit_threshold is not None
                            and not model.is_mutable_collection(EXITS))
        self.gates_block = loop.exit_gate and loop.exit_at == "block"
        # Inference under a threshold stops its passes where every real token has exited: scoring, and a
        # cached call whose passes share a cache and whose gate reads the block, its rows' caches their
        # exiting passes' (`stopping`); over per-pass caches every pass runs (`Loop` doc).
        gated = self.exit_states and (not self.decode or (loop.shared_cache and self.gates_block))
        self.stops = not self.train and loop.steps > 1 and gated
        self.halt = _gate_stop(loop) if self.stops else None
        # Scoring stopping by row runs a pass over its rows still looping alone where its call allows
        # (`compactable`): a decision model's scoring opens the exit passes alone
        # (`DecisionModel.exit_logits`), sown once over every row after the passes.
        self.compacts = self.stops and not self.decode and loop.exit_by == "row"
        if loop.exit_gate and loop.exit_by == "row":
            # A row's gate pools its tokens: whole-row scoring's (`Loop.exit_by`).
            coordinates = (None if (metadata := self.inputs.get('attention_metadata')) is None
                           else metadata.coordinates)
            if self.decode or (coordinates is not None and coordinates.max_segments > 1):
                raise ValueError("a row's exit gate pools the row's tokens, which in decode are the tokens "
                                 "so far and in a packed row its documents': exit by token there "
                                 "(Loop.exit_by='token')")
        _, end = self.span
        if (self.decode and self.gates_block and model.is_mutable_collection(EXITS) and loop.steps > 1
                and end < model.num_layers):
            # Each earlier pass's coda would run for its exit, in a cache a gate on the block keeps none of
            # (`pass_entries`).
            raise ValueError("a cached call collecting every pass's exit runs each pass's coda, whose cache "
                             "a gate on the block's output keeps none of: collect its exits uncached")
        # A threshold reading a gate on the block's output runs no pass's coda (`Loop.exit_at`).
        self.exit_outputs = self.exiting and (model.is_mutable_collection(EXITS) or model.is_initializing()
                                              or (self.exit_states and not self.gates_block))

    @property
    def last_apart(self) -> bool:
        """Keep the final pass outside the scan when its cache or publications feed the coda."""
        return self.shared is not None or _coda_reads_block(self.model, self.span)

    @property
    def loop(self) -> Loop:
        return self.model.loop

    @property
    def valid(self) -> jax.Array | None:
        """The call's real tokens (`AttentionMetadata.valid`), None where every token is."""
        metadata = self.inputs.get('attention_metadata')
        return None if metadata is None else metadata.valid

    def exit_of(self, module, x, step: int | None, *, stop: bool, operands=None):
        """Pass `step`'s exit (from 0; None inside a scan, whose view its coda writes through) from its block
        output `x`, stopped where `stop`: the state a threshold selects of it (the coda's, or under
        `exit_at='block'` the block's own; a call's own stop keeps the coda's its rule read, `selects_block`),
        its normed exit state where a head or the gate reads it (the coda run on `x` in the pass's own cache,
        `_exit_state`), and the normed block output the gate reads under `exit_at='block'` (None
        otherwise). A scan's coda reads the call's inputs and the prelude's publications `operands` hands
        it (`stepped`'s), the call's own where None."""
        loop = self.loop
        x = _stopped(x, stop)
        gated = module.exit_states(x) if self.gates_block else None
        leaving = output = None
        if self.exit_outputs or loop.exit_at == "coda":
            inputs, store = (self.inputs, self.prelude) if operands is None else operands[:2]
            leaving = (self.coda(module, x, inputs, store) if step is None else
                       _exit_state(module, x, step, train=self.train, decode=self.decode, store=self.left,
                                   **self.inputs))
            output = module.exit_states(leaving)
        return (x if self.selects_block else leaving), output, gated

    @property
    def selects_block(self) -> bool:
        """Whether a pass's exit hands on its block output, the coda run once on the chosen states after the
        passes: under a threshold reading a gate on the block's output (`Loop.exit_at='block'`)."""
        return self.gates_block

    def sown(self, module, output, gated, leaving=None):
        """Publish the selected exit and, when requested, the detached refinement estimates."""
        logit = (gate_logit(module, output if gated is None else gated, self.valid)
                 if self.loop.exit_gate else None)
        if not module.is_initializing():
            if logit is not None:
                module.sow(EXITS, 'logits', logit)
            if output is not None:
                module.sow(EXITS, 'states', module.head_states(output))
        if logit is not None and leaving is not None:
            self.exited.append((leaving, logit))
        return logit

    def ran(self, module, x, passes=None):
        """Every pass of the block over `x`, its input (`injected`): the first (`run_block`, through the
        shared cache's view under `shared_cache`), its state moved under `euler` (`damped`), then every
        later one (under one scan, `counted_step`, where a count `passes` is given, else `fixed`). Its
        state; what each pass exits stays in `exited`, the publications the last left in `left`."""
        loop = self.loop
        x, bank = self.opened(module, x)
        if self.exits_apart:
            self.first_exit = (x, self.left if _coda_reads_block(module, self.span) else None)
        if self.driven is not None:
            # A caller's own later passes in `fixed`'s order, every one traced alone (`unrolled`).
            x, _ = self.fixed(x, bank)
            return x
        reads = residual_reads(loop)
        sows = (answers_refined(loop) and module.is_mutable_collection(REFINEMENT)
                and not module.is_initializing())
        if sows and loop.walk.latest and passes is None and not self.stops:
            self.estimates = []
        if sows and reads is not None and reads.shortcut:
            # Keep exactly the same point as a shorter prefix. Only the memory
            # lanes live in stream precision, even when the stream is bfloat16.
            self.mid = jax.lax.stop_gradient(bank)
            if passes is None:
                self.mid_step = max(1, (loop.steps - 1) // 2) if loop.steps > 1 else 0
            else:
                self.mid_step = jnp.where(passes > 1, jnp.maximum(1, (passes - 1) // 2), 0)
        if reads is not None and not loop.walk.latest:
            x, bank = self.sampled(module, x, bank)
        elif passes is None:
            x, bank = self.fixed(x, bank)
        else:
            # A count given per call runs every later pass the loop's `steps` allow under one scan, each where
            # its step is below the count (`counted_step`): one program for every count, a scan a run of
            # passes alike in whether the pass before each exits (`exit_runs`); under a cut, its held passes
            # and the window it trains apart (`loop_window`).
            runs = self.exit_runs(range(1, loop.steps))
            if window_taken(self, runs):
                thetas = _theta(module, loop, runs[0][0], rows=True)
                shared = None if thetas is not None else _theta(module, loop, range(1, 2))
                state, _ = cut_window(self, x, bank, passes, thetas, shared, exits=runs[0][1])
                x, bank = self.left_exits(state, None, runs[0][0], passes, runs[0][1])
            else:
                for steps, exits in runs:
                    x, bank = self.scanned(x, bank, steps, exit_stop=False, enter_stop=False, passes=passes,
                                           exits=exits)
        if sows and bank is not None:
            self.sow_walk(module, bank, passes)
        if self.refining is not None and not module.is_initializing():
            module.sow(REFINEMENT, "estimate", self.queried(module, bank))
        return x

    def sow_walk(self, module, bank, passes):
        """Publish detached offsets. Counted walks keep at most one intermediate bank."""
        def keep(name, value):
            if value is not None:
                module.sow(REFINEMENT, name, jax.lax.stop_gradient(value))

        first = bank_point(self.first_offsets)
        keep("anchor", self.injected)
        keep("first", first)
        keep("last", bank_point(bank))
        keep("lanes_last", bank_lanes(bank))
        keep("total_passes", jnp.asarray(self.loop.steps if passes is None else passes, jnp.int32))
        if self.estimates:
            history = jax.tree.map(lambda *chunks: jnp.concatenate(chunks), *self.estimates)
            estimates = bank_point(history)
            keep("before", first if len(estimates) == 1 else estimates[-2])
            keep("estimates", estimates)
            keep("lanes_history", bank_lanes(history))
        if self.mid is not None:
            # The midpoint's time is where the walk stands with it (`state_times`), from which a shortcut's
            # second half steps (`objectives.refinement._shortcut`): read as the time of the evaluation that
            # made it, both halves of a four-pass spread walk took time 0.
            plan = evaluation_plan(self.loop.sampler, self.loop.steps, self.loop.horizon)
            times = jnp.asarray(state_times(plan), jnp.float32)
            keep("mid", bank_point(self.mid))
            keep("lanes_mid", bank_lanes(self.mid))
            keep("mid_time", times[self.mid_step])
            keep("mid_step", jnp.asarray(self.mid_step, jnp.int32))

    def remember(self, bank, step):
        if self.estimates is not None:
            self.estimates.append(jax.tree.map(lambda leaf: jax.lax.stop_gradient(leaf)[None], bank))
        if self.mid_step is not None and step == self.mid_step:
            self.mid = jax.lax.stop_gradient(bank)

    def opened(self, module, x):
        """The block's first pass over its input `x` (`injected`): the block's own (`run_block`, through the
        shared cache's view under `shared_cache`), its state moved under `euler` (`damped`), or a caller's
        own (`Driven.first`). Its state and bank (a driven loop's carry), the publications it left in
        `left`."""
        loop = self.loop
        self.injected = x
        if self.driven is not None:
            given = self.given(self.inputs, self.prelude)
            carry = self.driven.first(module, x, given)
            self.left = given.get("kv_store")
            return self.driven.state(carry), carry
        first_pass = self.run_block if self.shared is None else nn.map_variables(
            self.run_block, mapped_collections=WRITTEN, trans_in_fn=self.shared.first,
            trans_out_fn=self.shared.outside, mutable=True)
        reads = residual_reads(loop)
        if reads is not None and module.is_initializing():
            # Every read drawn whatever count of passes a model is first drawn at (`draw_reads`).
            draw_reads(module, x)
        before = _draws(module)
        x, bank, self.left = first_pass(module, module.norm(x + self.injected) if loop.reinject else x,
                                        store=self.prelude, **self.inputs)
        # Whether the block draws from a stream of the call's (`make_rng`): its dropout, a memory mixer's
        # network's, a router's noise, whatever module of it draws (row 15800), each later pass alike.
        self.draws = _draws(module) > before
        if loop.euler and loop.steps > 1:
            # An Euler loop's first pass moves its state as every later one does (`Loop.euler`).
            x = damped(self.injected, x, loop.steps)
        self.first_offsets = bank if reads is not None else None
        return x, bank

    def later_at(self, module, x, bank, step):
        """Later pass `step` (a traced int32, 1 the second) from the state `x` and bank the pass before left,
        over the call's own collections, its θ its step's row (`_theta`), the exit of the pass before read
        where every pass exits and its step norm reads it: the pass a caller running a loop's passes one call
        each runs (`LoopPiece`). Its state, its bank and the publications it leaves."""
        if self.driven is not None:
            given = self.given(self.inputs, self.prelude)
            held = self.driven.later(module, step, self.injected, bank, given)
            return self.driven.state(held), held, given.get("kv_store")
        rows = _theta(module, self.loop, range(1, self.loop.steps), rows=True)
        theta = (_theta(module, self.loop, range(1, 2)) if rows is None
                 else jax.tree.map(lambda row: row[step - 1], rows))
        # The pass before's exit is read here only as the norm this pass enters by, which an exit hands on
        # where no coda runs after the block (`stepped`'s `normed`): a coda after it is the closing piece's,
        # over the publications the block's last pass leaves (`_piece`), and none runs here.
        (x, bank), _, left = self.stepped(module, (x, bank), theta, step=step,
                                          exits=self.span[1] == module.num_layers)
        return x, bank, left

    def queried(self, module, last):
        """The refined query at the call's times (`refining`) after the walk: one more evaluation of the
        block, a pass's (`run_block`, checkpointed as each is), from the walk's input at the point between
        its first offsets and `last` (`refined_point`), both cut from the gradient, under the parameters the
        passes read, every collection the block writes left as the passes left it (`refined`'s call writes
        none). Its sub-blocks' offsets, the estimate an objective regresses."""
        reads = residual_reads(self.loop)
        assert reads is not None and self.first_offsets is not None and self.injected is not None
        anchor = jax.lax.stop_gradient(self.injected)
        times = token_times(self.refining, anchor.shape[:-1])
        point = jax.tree.map(lambda first, end: refined_point(first, end, times), self.first_offsets, last)
        # The reads' weights at the times as `refined` forms them: one scalar's `[knots]`, a row's
        # `[B, 1, knots]`, a token's `[B, S, knots]`.
        weights = reads.row_weights(tau=jnp.asarray(self.refining, jnp.float32))
        weights = weights[:, None] if weights.ndim == 2 else weights
        unwritten = nn.map_variables(self.run_block, mapped_collections=True, init=False, mutable=False)
        _, estimate, _ = unwritten(module, anchor, (point, weights), **self.inputs)
        return bank_point(estimate)

    def sampled(self, module, x, first):
        """A residual-read loop's later evaluations by its sampler (`Loop.sampler`, `evaluation_plan`), its
        exit the pass before's where every pass exits: each evaluation's point formed from the walk
        (`walked_point`: the latest estimate, the chord toward it from the first pass's offsets `first`, an
        integration's state or a Heun step's trial point) and its weights at its time, and what it leaves
        moving the walk (`walked_moved`). An inference's evaluations run as `fixed` runs its passes
        (`form`): under one scan of their collections, a row of the plan a step (`scanned`), but a last one
        apart where the coda reads the last evaluation's publications or a shared cache's; a training step's,
        and any other, each traced alone over its own (`own_view`), drawing every stream it reads (its
        dropout's, its stochastic rounding's) as each pass alone does. The state the coda reads
        (`integrated`)."""
        loop = self.loop
        reads = residual_reads(loop)
        plan = evaluation_plan(loop.sampler, loop.steps, loop.horizon)
        if not plan:
            # One evaluation, its first pass: no offsets formed where none are read or sown.
            return x, first
        assert reads is not None and first is not None
        if loop.walk.integrates and len(plan) > 1 and _coda_reads_block(module, self.span):
            # Its coda reads the state its integration ends at, which no evaluation's layers published.
            raise ValueError(f"under the {loop.sampler!r} sampler the coda reads the integration's endpoint, "
                             "which no evaluation of the block published: a coda reading what the block's "
                             "layers publish runs under the fixed or rising sampler")
        rows = plan_steps(plan, bank_point(first).dtype)
        scanned = range(1, len(plan) + 1 - self.last_apart)
        latest, slope = first, bank_point(first)
        if not self.train and self.form(scanned) == "scanned":
            for steps, exits in self.exit_runs(scanned):
                x, (latest, slope) = self.scanned(x, None, steps, exit_stop=False, enter_stop=False,
                                                  walk=(first, rows, latest, slope), exits=exits)
        else:
            scanned = range(1, 1)
        if len(scanned) == len(plan):
            return self.integrated(module, x, latest, len(plan))

        def evaluate(index, evaluation, point):
            nonlocal x
            weights = reads.row_weights(index=index, tau=evaluation.tau)
            x, offsets = self.unrolled(x, point, index + 1, self.own_view(index + 1), exit_stop=False,
                                       enter_stop=False, theta=weights)
            return offsets
        # The walk finished before its state is read: each evaluation moves it (`evaluate`).
        latest = walk(plan, first, evaluate, start=len(scanned), walked=(latest, slope), rows=rows,
                      observe=self.remember if self.mid is not None else None)
        return self.integrated(module, x, latest, len(plan))

    def integrated(self, module, x, latest, evaluations: int):
        """The state the coda reads after a walk of `evaluations` later evaluations ending at `latest`
        (`sampled`): an estimating sampler's last evaluation's own `x`; an integration's, the block's input
        plus its endpoint's offsets (one Euler step's, its one evaluation's own, never rebuilt from its
        offsets)."""
        loop = self.loop
        if loop.walk.integrates and evaluations > 1:
            wide = at_least_fp32(x.dtype)
            assert self.injected is not None
            endpoint = self.injected.astype(wide) + jnp.sum(bank_point(latest), axis=0)
            x = endpoint.astype(_stream_dtype(module, self.injected))
        return x, latest

    def pass_block(self, module, x, bank=None, *, store=None, **inputs):
        """One pass of the block (`_passed`) over `x` and `bank`, reading `store`'s publications."""
        # The whole stack's block reads no span; every other its own.
        block = None if self.loop.layers is None and self.loop.blocks is None else self.span
        return _passed(module, x, bank, block=block, train=self.train, decode=self.decode, store=store,
                       **inputs)

    def coda(self, module, x, inputs: dict, store):
        """Run the layers after the repeated block over this pass's output and publications."""
        _, end = self.span
        layers = self.model.num_layers
        if end == layers:
            return x
        return _part(module, x, span=(end, layers), train=self.train, decode=self.decode,
                     kv_store=None if store is None else dict(store), **inputs)

    def given(self, inputs: dict, store) -> dict:
        """Each pass receives the same inputs and a private copy of any shared publications."""
        return {**inputs, "train": self.train, "decode": self.decode,
                **({} if store is None else {"kv_store": dict(store)})}

    def exits_before(self, step: int) -> bool:
        """Whether the pass before later pass `step` exits inside the passes (`Loop.exits_at`, `exiting`)."""
        return self.exiting and self.loop.exits_at(step - 1)

    def exit_runs(self, steps: range) -> list[tuple[range, bool]]:
        """`steps`, later passes, cut into runs alike in whether the pass before each exits
        (`exits_before`), each with it: a scan's passes share one program, so a pass whose exit no loss
        scores runs no coda beside one whose exit it does."""
        runs: list[tuple[range, bool]] = []
        for step in steps:
            exits = self.exits_before(step)
            if runs and runs[-1][1] == exits:
                runs[-1] = (range(runs[-1][0].start, step + 1), exits)
            else:
                runs.append((range(step, step + 1), exits))
        return runs

    def fixed(self, x, bank):
        """Run later passes with a static gradient cut. Split at the cut and isolate the last pass
        when it owns the shared cache or publishes values to the coda."""
        if self.stops and (not self.decode or x.shape[1] == 1):
            # A cached call of several tokens runs every pass (`Loop`'s doc); a capture of any method keeps
            # what no switch returns (a method's non-array return), each pass unrolled, where no cache keeps
            # each row's exiting pass's writes (`_kept_exits`).
            if not captures_any_method(self.model):
                return self.stopping(x, bank)
            if self.decode:
                raise ValueError("a cached call keeps each row's exiting pass's cache by switches, which "
                                 "return no method's non-array: capture the modules' calls "
                                 "(capture_intermediates=True)")
        loop, last_apart = self.loop, self.last_apart
        cut = None if loop.backprop_steps is None else loop.steps - loop.backprop_steps
        scanned = range(1, loop.steps - last_apart)
        segments = ((scanned,) if cut is None or cut not in scanned else
                    (range(scanned.start, cut), range(cut, cut + 1), range(cut + 1, scanned.stop)))
        for steps, exits in (run for segment in segments for run in self.exit_runs(segment)):
            # A pass at or before the cut exits without passing its own gradient back.
            exit_stop, enter_stop = cut is not None and steps.stop - 1 <= cut, steps.start == cut
            form = self.form(steps)
            if form == "unrolled":
                for step in steps:
                    x, bank = self.unrolled(x, bank, step, self.own_view(step), exit_stop=exit_stop,
                                            enter_stop=step == cut)
            elif form == "once":
                x, bank = self.once(x, bank, steps, exit_stop=exit_stop, enter_stop=enter_stop, exits=exits)
            else:
                x, bank = self.scanned(x, bank, steps, exit_stop=exit_stop, enter_stop=enter_stop,
                                       exits=exits)
        if last_apart and loop.steps > 1:
            # The last pass apart, cut as its segment of the scan would be.
            last = loop.steps - 1
            x, bank = self.unrolled(x, bank, last, self.own_view(last),
                                    exit_stop=cut is not None and last <= cut, enter_stop=last == cut)
        return x, bank

    def form(self, steps: range) -> Literal["unrolled", "once", "scanned"]:
        """How the later passes `steps` run (`fixed`, `sampled`): each traced alone (`unrolled`), each its own
        call of one program traced once (`once`), or under one scan (`scanned`)."""
        model, loop = self.model, self.loop
        # A training step whose block draws dropout masks, its own or the running adapter's branches'
        # (`adapter_dropout`: an adapter on this decoder or on a model holding it, any target), keeps the
        # scan, whose split of the step's key (`split_rngs`, below Linen's own fold, which no public form
        # reads) a saved run's exact resume draws its masks by (row 15682).
        dropped = model.drops_masks or adapter_dropout()
        # A step whose quantized products round their gradients stochastically draws Qwix's stream in
        # every pass (`QuantizedTrace.rounds_stochastically`), which neither one program's call nor the
        # scan carries: where it drops no masks of its own its passes are traced apart, each drawing every
        # stream it reads, as before they were called (`once`), and an initialization's alike.
        trace = _cache.QUANTIZED_TRACE.value
        rounds = trace is not None and trace.rounds_stochastically
        apart = self.train and not dropped and (model.is_initializing() or rounds)
        if (len(steps) <= 1 or apart or self.driven is not None
                or (self.exiting and (self.decode or _coda_reads_block(model, self.span)))
                or captures_any_method(model)):
            # One pass is its own program, as each is where a training step draws its parameters or its
            # rounding; a decode's exits write their codas' caches pass by pass; a capture of any method
            # keeps what no scan stacks (a method's non-array return).
            return "unrolled"
        # Any other step whose block draws from a stream of the call's (`draws`, its first pass's: a memory
        # mixer's network's dropout, row 15800) keeps the scan too: one program's call draws from no stream
        # (`once`), which stacks no pass's residuals (the module's account), the block traced once for them.
        if (self.train and not dropped and not self.draws
                and (residual_reads(loop) is None or not isinstance(model, BankedStacks)
                     or not _scan_reads(model))):
            return "once"
        return "scanned"

    def stopping(self, x, bank):
        """Use the stopping rule to finish a row, retaining its state and cache at that exit."""
        model, loop, halt = self.model, self.loop, self.halt
        assert halt is not None, "a loop stops by a stop (`stops`)"
        _, end = self.span
        real = jnp.ones(x.shape[:2], bool) if self.valid is None else self.valid.astype(bool)
        stopping = Stopping(halt, loop.steps, real)
        # A cached call's block cache as each row's exiting pass left it, chosen as its rows exit
        # (`_kept_exits`).
        chosen = self.block_cache(model) if self.decode else None
        normed_output = end == model.num_layers and model.normed_output

        def run(module, state, *, step, rows, normed, theta=None):
            carry, left = state
            return self.stopped_pass(module, carry, left, step=step, normed=normed if normed_output else None,
                                     rows=rows, theta=theta)

        def exiting(module, state, *, step):
            (x, _), _ = state
            # A scan's traced step runs its coda through the scan's view of its pass (`stop_scanned`).
            selected, output, gated = self.exit_of(module, x, step if isinstance(step, int) else None,
                                                   stop=False)
            assert selected is not None, "a stop selects a state: the coda's, or the block's own"
            states = None if output is None else module.head_states(output)
            return selected, PassExit(states, self.sown(module, output, gated)), output

        def compacting(state):
            _, left = state
            return self.compacts and compactable(model, (self.inputs, self.prelude, left), *x.shape[:2])

        def ran(state):
            # The publications the pass left, which its exit's coda reads (`exit_of`), and under a cache the
            # block's entries each row's exiting pass leaves.
            nonlocal chosen
            _, self.left = state
            if chosen is not None:
                chosen = self._kept_exits(chosen, self.block_cache(model), stopping.exited[:, 0])

        state = ((x, bank), self.left)
        # The passes after the stop's first read under one scan (`stop_scanned`), but where a pass's writes
        # ride a cache (each row's exiting pass's kept, a shared one), a driven loop's passes (its own, a
        # step static) or a coda reading the block's publications (each pass's own) trace each alone.
        # The scan's the last passes after the first read alike in whether the pass before each read its
        # exit, whose norm its step norm reads (`normed`), as it was placed; those before, each alone.
        start, after_read = loop.steps - 1, stopping.reads(loop.steps - 2)
        while start - 1 > stopping.first_read and stopping.reads(start - 2) == after_read:
            start -= 1
        rolled = range(start, loop.steps)
        if (len(rolled) > 1 and stopping.rolls and not self.decode and self.shared is None
                and self.driven is None and not _coda_reads_block(model, self.span)):
            state, normed = stopping.passes(model, state, range(rolled.start), run=run, exiting=exiting,
                                            compacting=compacting, ran=ran)
            state = self.stop_scanned(stopping, state, rolled, run=run, exiting=exiting,
                                      compact=compacting(state),
                                      normed=normed if after_read and normed_output else None)
        else:
            state, _ = stopping.passes(model, state, range(loop.steps), run=run, exiting=exiting,
                                       compacting=compacting, ran=ran)
        (x, bank), self.left = state
        if chosen is not None:
            for name, entries in chosen.items():
                model.put_variable('cache', name, entries)
        self.stopped = stopping.stopped()
        return x, bank

    def stop_scanned(self, stopping: Stopping, state, steps: range, *, run, exiting, compact: bool, normed):
        """The later passes `steps` of a stop (`stopping`) after the first exit it reads, under one scan over
        their collections (`PassStack`, each pass's block and the coda its exit runs), each step one pass's
        schedule (`Stopping.ran_pass`, `Stopping.read` where the stop reads any of them) at its traced step:
        one pass's program and one read's, whatever the count of passes, where each traced alone held a
        pass's every bucket again (`compacted`). With `normed`, the norm the read before the first of them
        gave, each pass's step norm reads the norm of the read before it, carried as it was placed; else
        each norms its state itself, as each pass alone after a pass the stop does not read. The passes'
        carry as the last left it."""
        model, loop = self.model, self.loop
        reading = [stopping.reads(step) for step in steps]

        carried = normed is not None

        def later(module, carry, step_inputs):
            state, held, normed = carry
            step, read, theta = step_inputs
            stopping.restored(held)
            passed = functools.partial(run, theta=_theta(module, loop, steps) if theta is None else theta)
            state = stopping.ran_pass(module, state, step, run=passed, compact=compact, normed=normed)
            if any(reading):
                read_normed = stopping.read(module, state, step, exiting=exiting, reading=read)
                normed = read_normed if carried else None
            return (state, stopping.carry(), normed), stopping.widths.pop()

        (state, held, _), widths = self.scan(later, steps, (state, stopping.carry(), normed), (
            jnp.arange(steps.start, steps.stop, dtype=jnp.int32), jnp.asarray(reading),
            _theta(model, loop, steps, rows=True)), exits_after=True)
        stopping.restored(held)
        stopping.widths.append(widths)
        return state

    def stopped_pass(self, module, carry, left, *, step, normed, rows, theta=None):
        """Pass `step` of `stopping`, from the state and bank `carry`, the step norm reading the exit's
        `normed` output (`stepped`): over its own collections (`own_view`), or a scan's traced step over
        the scan's view of them with its θ `theta` (`stop_scanned`); over the rows still looping alone
        where it compacts them (`rows`, the batch rows whose every real token has stopped: `compacted`, the
        publications of the rows it leaves out kept as the last pass, `left`, left them), else over all
        (`rows` None)."""
        view = self.own_view(step) if isinstance(step, int) else None

        def ran(module, carry, operands):
            normed, *passed = operands
            carry, _, left = self.stepped(module, carry, theta, step=step, view=view, normed=normed,
                                          operands=tuple(passed), exits=False)
            return carry, left
        operands = (normed, self.inputs, self.prelude, self.injected)
        if rows is None:
            return ran(module, carry, operands)
        return compacted(ran, module, carry, operands, rows, carry[0].shape[1], whole=left)

    def block_cache(self, module) -> dict:
        """The block's entries of the cache as the pass that just ran left them (its layers', a run's among
        them: `group_layers`)."""
        first, end = self.span
        # Its own containers: Flax publishes a later pass's writes into the scope's dicts in place
        # (`Scope.put_variable`), which entries held by reference would follow (row 12928).
        return jax.tree.map(lambda leaf: leaf, {
            name: value for name, value in module.variables.get('cache', {}).items()
            if (run := group_layers(name)) is not None and first <= run.start and run.stop <= end})

    @staticmethod
    def _kept_exits(chosen: dict, latest: dict, exited: jax.Array) -> dict:
        """The block cache each row's exiting pass leaves (`exit_choice`, one pass a row under
        `exit_by='row'`): `chosen`, the entries as the passes before left them for the rows already
        `exited`, `latest`'s, this pass's, for the rest; a later call's tokens read each earlier row's
        exiting pass's keys, values and states. One cache beside the working one, never one a pass (row
        13059). An entry holding no row axis (a pool of pages) keeps no row's pass, and is refused."""
        batch = exited.shape[0]

        def kept(axis: int, held, last):
            # `axis` an entry's rows: after its layers in a banked run's (`row_axis`).
            if last is held or last.ndim <= axis:
                return last
            if last.shape[axis] != batch:
                raise ValueError("a cached call skipping its passes keeps each row's exiting pass's cache, "
                                 f"and an entry of shape {last.shape} holds no row of its {batch}: a pool of "
                                 "pages; serve a looped decoder's early exit over a dense cache")
            rows = exited.reshape(*(1,) * axis, batch, *(1,) * (last.ndim - axis - 1))
            return jnp.where(rows, held, last)
        def entry(name: str, entries):
            return jax.tree_util.tree_map_with_path(
                lambda path, held, last: kept(row_axis((jax.tree_util.DictKey(name), *path)), held, last),
                chosen[name], entries)
        return {name: entry(name, entries) for name, entries in latest.items()}

    def own_view(self, step: int):
        first, end = self.span
        offset = pass_offset(self.loop, self.model.num_layers, step, self.block)
        return self.shared or PassView(offset, first, end - first)

    def unrolled(self, x, bank, step: int, view, *, exit_stop: bool, enter_stop: bool, theta=None):
        """A later pass traced alone over `view`'s collections, the one before it exiting first if all do;
        `theta`, its own where its walk gives it (`sampled`), else its step's (`_theta`)."""
        model = self.model
        _, end = self.span
        normed = None
        if self.exits_before(step):
            selected, output, gated = self.exit_of(model, x, step - 1, stop=exit_stop)
            self.sown(model, output, gated, selected)
            normed = output if end == model.num_layers and model.normed_output else None
        (x, bank), _, self.left = self.stepped(model, (x, bank), theta, step=step, view=view, normed=normed,
                                               enter_stop=enter_stop, exits=False)
        if self.loop.walk.latest:
            self.remember(bank, step)
        return x, bank

    def stepped(self, module, carry, theta=None, *, step=None, view=None, normed=None, exit_stop=False,
                enter_stop=False, operands=None, block=None, exits=True):
        """One later pass from the state and bank `carry` the pass before left, the one step every driver
        runs (`fixed`'s forms, `counted_step`, `sampled`, `stopping`, a driven loop's): where every pass exits
        and `exits` asks it, the exit of the pass before it first (its exit state and its normed output, a
        scan's outputs where read: `exit_states`, `exit_outputs`), whose norm its step norm reads, else the
        `normed` output of an exit its driver read; then the pass entered (`_entered`, `injected` its block's
        input), its block (`block`, `run_block` where None) run over `view`'s collections (the scan's or the
        call's own where None) reading `store`'s publications and the call's `inputs` (`operands`, the call's
        own where None: a compacted pass's rows), and stepped (`_stepped`); a driven loop's, the caller's own
        (`Driven.later`). Its state and bank, its exit, and the publications it leaves; θ `theta` its step's
        where None (`_theta`)."""
        inputs, store, injected = (self.inputs, self.prelude, self.injected) if operands is None else operands
        if self.driven is not None:
            # A driven loop's passes run each over its own collections (`form`'s `unrolled`).
            driven = self.driven
            assert view is not None

            def later(module, carry, given):
                carry = driven.later(module, step, injected, carry, given)
                return carry, given.get("kv_store")
            run = nn.map_variables(later, mapped_collections=WRITTEN, trans_in_fn=view.inside,
                                   trans_out_fn=view.outside, mutable=True)
            _, held = carry
            held, left = run(module, held, self.given(inputs, store))
            return (driven.state(held), held), (None, None, None), left
        x, bank = carry
        if theta is None and isinstance(step, int):
            theta = _theta(module, self.loop, range(step, step + 1))
        exited = (None, None, None)
        if exits and self.exiting:
            # A scan's pass's coda reads the prelude's publications (`coda`), a coda reading the block's
            # having unrolled the passes (`fixed`).
            selected, output, gated = self.exit_of(module, x, None, stop=exit_stop, operands=operands)
            normed = output if self.span[1] == module.num_layers and module.normed_output else None
            exited = (selected if self.exit_states else None, output if self.exit_outputs else None, gated)
        entered, bank = _entered(module, x, bank, injected, stop=enter_stop, normed=normed, theta=theta)
        run = block or self.run_block
        if view is not None:
            run = nn.map_variables(run, mapped_collections=WRITTEN, trans_in_fn=view.inside,
                                   trans_out_fn=view.outside, mutable=True)
        with passed_with(self.loop.router_weights(step)):
            out, bank, left = run(module, entered, bank, store=store, **inputs)
        return (_stepped(self.loop, out, entered, injected), bank), exited, left

    def pass_stack(self, steps: range, *, stacked: bool, exits_after: bool = False
                   ) -> tuple[PassStack, tuple[str, ...]]:
        """What the passes `steps` write, as `PassStack` maps it, and the collections it maps: stacked for a
        scan of them (`scanned`), or unstacked, one pass's alone, for a call of the passes' program
        (`once`). Each pass's collections are its view's (`PassView`), under its coda's where the pass before
        it exits (`ExitingPass`, `exits_before`), or with `exits_after`, a stop's, the coda's its own exit
        runs after it."""
        model, loop = self.model, self.loop
        layers = model.num_layers
        first, end = self.span
        views = [PassView(pass_offset(loop, layers, step, self.block), first, end - first) for step in steps]
        if exits_after:
            # A stop's pass, its exit read after it, the coda under that exit's own entries (`_exit_state`).
            if end < layers:
                views = [ExitingPass(view, PassView(exit_offset(loop, layers, step), end, layers - end))
                         for view, step in zip(views, steps, strict=True)]
        elif self.exiting:
            views = [ExitingPass(view, PassView(exit_offset(loop, layers, step - 1), end, layers - end))
                     if self.exits_before(step) else view for view, step in zip(views, steps, strict=True)]
        # The collections a pass sows into beside those a stack writes, which an unrolled pass appended
        # to: those the first pass made, and captured intermediates, which a capture of a module only the
        # later passes call first makes inside the scan (the final norm `_preamble` reads by).
        appended = frozenset(collection for collection in (*model.variables, 'intermediates')
                             if model.is_mutable_collection(collection)) - {*WRITTEN, 'params', 'constants'}
        stack = PassStack(views, shared=self.shared is not None, appended=appended, stacked=stacked)
        return stack, (*WRITTEN, *sorted(appended))

    def once(self, x, bank, steps: range, *, exit_stop: bool, enter_stop: bool, exits: bool = True):
        """Trace one later pass and reuse it without stacking the backward residuals. Each call
        appends its own router and diagnostic output in pass order."""
        model, loop = self.model, self.loop
        rows = _theta(model, loop, steps, rows=True)
        program = _traced_once(self, exit_stop=exit_stop, enter_stop=enter_stop, exits=exits)
        passed = []
        for index, step in enumerate(steps):
            view, mapped = self.pass_stack(range(step, step + 1), stacked=False)
            theta = (_theta(model, loop, steps) if rows is None
                     else jax.tree.map(lambda row, index=index: row[index], rows))
            run = nn.map_variables(program, mapped_collections=mapped, trans_in_fn=view.inside,
                                   trans_out_fn=view.outside, mutable=True)
            (x, bank), exited = run(model, (x, bank), theta, (self.inputs, self.prelude, self.injected),
                                    jnp.asarray(step, jnp.int32))
            passed.append(exited)
            self.remember(bank, step)
        # Each pass's exit sown in pass order as an unrolled pass sows its own (`sown`), its gate reading
        # that pass's states alone: a stack of every pass's, as a scan's outputs are, sets a pass axis
        # before a batch split over a mesh, whose rows the gate's projection cannot merge with it.
        for leaving, output, gated in passed:
            if output is not None or gated is not None:  # an exit a head, gate or threshold reads
                self.sown(model, output, gated, leaving)
        return x, bank

    def scanned(self, x, bank, steps: range, *, exit_stop: bool, enter_stop: bool, passes=None, walk=None,
                exits: bool = True):
        """Apply the later passes under one lifted scan, collecting the detached history only when
        refinement needs it. Cached passes and early exits preserve their own carry. `exits`, whether the
        pass before each exits (`exit_runs`: alike over `steps`)."""
        model, loop, shared = self.model, self.loop, self.shared
        # Each shared pass reads the step's entering cache, else, where the step enters none, the cache
        # the first pass just opened, whose later writes the scan's dropped carry takes.
        entering_cache = None if shared is None else (shared.entering if shared.entering is not None
                                                     else model.variables.get('cache') or None)

        def later(module, carry, step_inputs):
            # The block's input, its per-layer inputs and the entering cache close over the scan.
            theta, step, row = step_inputs
            theta = _theta(module, loop, steps) if theta is None else theta
            if walk is not None:
                x, (latest, slope) = carry
                first = walk[0]
                point = walked_point(row, first, latest, slope)
                (x, offsets), exited, _ = self.stepped(module, (x, point), theta, step=step,
                                                       exit_stop=exit_stop, enter_stop=enter_stop,
                                                       exits=exits)
                return (x, walked_moved(row, first, latest, slope, offsets)), exited
            if passes is not None:
                return self.counted_step(module, carry, theta, step, passes, steps.start, exits=exits), None
            if entering_cache is None:
                return self.stepped(module, carry, theta, step=step, exit_stop=exit_stop,
                                    enter_stop=enter_stop, exits=exits)[:2]
            reading = nn.map_variables(
                functools.partial(self.stepped, step=step, exit_stop=exit_stop, enter_stop=enter_stop,
                                  exits=exits),
                mapped_collections='cache', mutable=True,
                trans_in_fn=lambda variables: {**variables, 'cache': entering_cache})
            return reading(module, carry, theta)[:2]

        # Each pass's own θ row, if it holds one (a walk's evaluation its weights at its time), and its step.
        if walk is None:
            thetas, rows = _theta(model, loop, steps, rows=True), None
        else:
            _, plan, latest, slope = walk
            reads = residual_reads(loop)
            assert reads is not None, "a walk's evaluations are a residual-read loop's"
            rows = jax.tree.map(lambda column: column[steps.start - 1:steps.stop - 1], plan)
            thetas = reads.row_weights(index=jnp.arange(steps.start - 1, steps.stop - 1), tau=rows.tau)
            bank = (latest, slope)
        xs = (thetas, jnp.arange(steps.start, steps.stop, dtype=jnp.int32), rows)
        carry = (x, bank) if passes is None or walk is not None else (x, bank, exit_buffers(
            model, x, len(steps), *(exits and kept for kept in (self.exit_states, self.exit_outputs,
                                                                 self.gates_block))),
            gradient_taps(model, self.pass_stack(steps, stacked=True)[0].views))
        if self.estimates is not None or self.mid is not None:
            # Carry the midpoint only for a shortcut query. The optional static
            # history contains the points that a best-pass target compares.
            def keeping(module, carry, step_inputs):
                state, mid = carry
                ran, exited = later(module, state, step_inputs)
                current = jax.lax.stop_gradient(ran[1] if walk is None else ran[1][0])
                if mid is not None:
                    take = step_inputs[1] == self.mid_step
                    mid = jax.tree.map(lambda new, old: jnp.where(take, new, old), current, mid)
                return (ran, mid), (exited, current if self.estimates is not None else None)
            (state, self.mid), (exited, estimates) = self.scan(keeping, steps, (carry, self.mid), xs)
            if self.estimates is not None:
                self.estimates.append(estimates)
        else:
            state, exited = self.scan(later, steps, carry, xs)
        return self.left_exits(state, exited, steps, passes, exits)

    def left_exits(self, state, exited, steps: range, passes, exits: bool):
        """The state and bank a scan of the later passes `steps` left (`scanned`, `loop_window.cut_window`),
        their exits sown where `exits` reads them (`_sown_exits`), each beside whether it ran under a count
        `passes` given per call."""
        (x, bank), (leavings, outputs, gated) = scan_left(state, exited)
        if exits and (self.exit_outputs or gated is not None):
            ran = None if passes is None else jnp.arange(steps.start, steps.stop) < passes
            self.exited.extend(_sown_exits(self.model, leavings, outputs, gated, ran, self.valid))
        return x, bank

    def scan(self, later, steps: range, carry, xs, *, exits_after: bool = False, kept=None):
        """`later(module, carry, x)` over the later passes `steps` under one scan of their collections
        (`pass_stack`, stacked; the coda each exit runs after it with `exits_after`), each pass's `x` its row
        of `xs`, a shared cache carried from pass to pass: the scan every scanning driver runs (`scanned`,
        `stop_scanned`). The carry the last pass left, and the passes' outputs stacked; with `kept(view,
        variables)`, what they write is its to keep (`loop_window._scanned`), not appended (`PassStack`)."""
        view, mapped = self.pass_stack(steps, stacked=True, exits_after=exits_after)
        shared = self.shared is not None
        stacked = tuple(collection for collection in mapped if not shared or collection != 'cache')
        scan = nn.scan(later, variable_axes={stacked: 0}, variable_carry='cache' if shared else False,
                       variable_broadcast=DenyList(mapped), split_rngs={'params': False, 'dropout': True},
                       length=len(steps), metadata_params={nn.PARTITION_NAME: None})
        return nn.map_variables(scan, mapped_collections=mapped, trans_in_fn=view.inside,
                                trans_out_fn=view.outside if kept is None else functools.partial(kept, view),
                                mutable=True)(self.model, carry, xs)

    def counted_step(self, module, carry, theta, step, passes, first: int = 1, *, exits: bool = True):
        """Run this pass below the count, its exit in row `step - first` of the carried exits, its parameters
        read through their carried taps (`gradient_taps`); the switch cuts gradients before the backprop."""
        # The pass checkpointed whole, its branch among them, not its block within the branch: the scan
        # saves each step's entering carry alone, as a loop of every pass saves its block's. The pass the
        # cut stops exits and enters stopped, where a static cut stops them (`fixed`).
        backprop = self.loop.backprop_steps

        def branched(module, carry, step, passes):
            at_cut = False if backprop is None else step == passes - backprop

            def ran(module, carry, held: bool = False):
                # A held pass, before the cut, passes no gradient back through its block; its exit, read from
                # the state stopped where it enters the coda, still trains the coda, norm and gate (`fixed`).
                state, exited, _ = taps_read(self.stepped, carry[3])(
                    module, carry[:2], theta, step=step, exit_stop=held or at_cut,
                    enter_stop=not held and at_cut, block=self.pass_block, exits=exits)
                state = jax.lax.stop_gradient(state) if held else state
                return (*state, exits_filled(carry[2], exited, step - first), taps_relayed(carry[3]))

            # A skipped pass hands its carry on: its exits' row as `exit_buffers` wrote it, its taps as is.
            skip, held = (lambda module, carry: carry), (lambda module, carry: ran(module, carry, held=True))
            branches = (skip, ran) if backprop is None else (skip, held, ran)
            return taps_stopped(lambda module, carry: sown_switch(
                counted_branch(step, passes, backprop), branches, module, carry), carry[3])(module, carry)

        stepping = nn.remat(fixed_remat(branched)) if self.loop.remat else branched
        return stepping(module, carry, step, passes)


def _draws(module: nn.Module) -> int:
    """How many keys `module` and every module below it have drawn from the call's streams but `params`
    (an initialization's, which draws parameters) so far (`make_rng`): Flax counts each scope's draws by
    stream in a tree beside its children's, which a lifted transform shares with the scopes it lifts
    (`flax.core.lift.pack`), so a pass that draws adds to it."""
    def counted(counters) -> int:
        return sum(counted(held) if isinstance(held, dict) else 0 if stream == 'params' else held
                   for stream, held in counters.items())
    return 0 if module.scope is None else counted(module.scope.rng_counters)


def _traced_once(passes: _Passes, *, exit_stop: bool, enter_stop: bool, exits: bool) -> Callable:
    """A later pass of `passes` (its scan's body, `_Passes.stepped`) as a Flax module function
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
        return passes.stepped(module, carry, theta, step=step, exit_stop=exit_stop, enter_stop=enter_stop,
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


def _handed_on(model, exited, last, threshold: float) -> jax.Array:
    """The state a loop under an exit threshold hands on (`_exited`), each token's exit pass, 1-based,
    written where a caller opens `EXIT_PASSES` (a write nothing reads otherwise): the choice its state is
    taken by, the last pass where no earlier one exits it, so one pass of a loop exits every token there."""
    chosen = jnp.ones(last.shape[:2], jnp.int32)
    if exited:
        last, chosen = _exited(exited, last, threshold)
    model.sow(EXIT_PASSES, 'chosen', chosen)
    return last


@dataclasses.dataclass(frozen=True)
class Driven:
    """A caller's own passes of a loop (`Loop.drive`): its first pass `first(model, a, stack)`, each later
    pass `later(model, step, a, carry, stack)` and the state each carry holds `state(carry)`, which `_Passes`
    runs in place of the block's own (`_passed`) under its views, exits, stop and coda."""

    first: Callable
    later: Callable
    state: Callable


def _driven(loop: Loop, model, x, stack: Mapping[str, object], *, first: Callable, later: Callable,
            state: Callable | None, piece: LoopPiece | None):
    """`Loop.drive`'s passes of `loop` over `model`'s stack from `x`: `run_loop`'s, its first pass and each
    later one the caller's own (`Driven`), each later pass over its own collections (`PassView`), so a cached
    call's every pass keeps its own cache."""
    if loop.exit_gate:
        raise ValueError("a driven loop's passes compute no exit gate (Loop.exit_gate): run_loop's passes do")
    if "kv_store" in stack:
        raise ValueError("a driven loop carries its passes' publications itself (`kv_store`): a call's stack "
                         "holds none")
    if loop.shared_cache and stack.get("decode"):
        raise ValueError("a driven loop's passes each keep a cache of their own: a cached call takes no "
                         "shared_cache")
    given = dict(stack)
    train, decode = bool(given.pop("train")), bool(given.pop("decode"))
    return run_loop(model, x, train=train, decode=decode, piece=piece,
                    driven=Driven(first, later, state or _carried), **given)


def _carried(carry):
    """A driven loop's state where its carry is the state itself (`Loop.drive`'s `state`)."""
    return carry


def _sown_exits(model, leavings, outputs, gated, ran, valid) -> list[tuple[jax.Array, jax.Array]]:
    """The scanned passes' exits (`_Passes.scanned`), their states a threshold selects `leavings` (None where
    no threshold reads them), their normed outputs `outputs` (None where no head reads them) and the states
    their gate reads `gated` (None where it reads the outputs: `Loop.exit_at`), stacked on a leading pass
    axis, sown into `exits` in pass order as `_Passes.exit_of` sows each: their gate logits (where the loop
    gates its exits, `gate_logit`) and the states the head reads; with `ran` (a count given per call),
    whether each pass ran, sown beside them (`ran`), a skipped pass's exit computed from a zero state. Their
    `(state, gate logit)` pairs for a threshold's choice (`_exited`). Each pass's gate reads its own states,
    as a pass the loop calls apart gates its own (`_Passes.once`): one projection over every pass's stacked
    rows set a pass axis before a batch split over a mesh, and its kernel's gradient, summed over every
    pass's rows at once, rounded apart from the loop of that many passes past check 1 (row 15977)."""
    read = outputs if gated is None else gated
    logits = ([gate_logit(model, read[index], valid) for index in range(read.shape[0])]
              if model.loop.exit_gate else None)
    if not model.is_initializing():
        for index in range(read.shape[0]):
            if logits is not None:
                model.sow(EXITS, 'logits', logits[index])
            if outputs is not None:
                model.sow(EXITS, 'states', model.head_states(outputs[index]))
            if ran is not None:
                model.sow(EXITS, 'ran', ran[index])
    return [] if logits is None or leavings is None else list(zip(leavings, logits, strict=True))


def gate_logit(model, output: jax.Array, valid: jax.Array | None) -> jax.Array:
    """The exit gate's logit `[..., B, S, 1]` of a pass's normed exit states `output` `[..., B, S, D]`:
    each token's (`Loop.exit_by='token'`), or one a row, the gate of the row's mean over its real tokens
    (`valid`, every token where None) broadcast over the row (`'row'`): the hazard the exit objective
    trains and a threshold reads, alike."""
    if model.loop.exit_by == "token":
        return model.early_exit_gate(output)
    # Over the tokens' axis, a scan's passes stacked before it alike.
    wide = at_least_fp32(output.dtype)
    # Selected, not weighed: a padding token's state is unspecified (`AttentionMetadata.valid`), a NaN among
    # them, whose product with zero is NaN.
    real = (jnp.ones(output.shape[-3:-1], bool) if valid is None else valid.astype(bool))[..., None]
    pooled = jnp.sum(jnp.where(real, output.astype(wide), 0), axis=-2, keepdims=True) / jnp.maximum(
        jnp.sum(real, axis=-2, keepdims=True).astype(wide), 1)
    return jnp.broadcast_to(model.early_exit_gate(pooled.astype(output.dtype)), (*output.shape[:-1], 1))


def _exited(exited, last, threshold: float) -> tuple[jax.Array, jax.Array]:
    """Each token's exiting pass's state (`exit_choice`), from the earlier passes' `(state, gate logit)`
    and the last pass's state, which a token none of them exits takes, and that pass, 1-based `[B, L]`."""
    choice = exit_choice([logit for _, logit in exited], threshold)
    leaving = jnp.stack([state for state, _ in exited] + [last])
    return (jnp.take_along_axis(leaving, choice[None, ..., None], axis=0)[0],
            choice.astype(jnp.int32) + 1)
