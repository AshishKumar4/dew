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

An inference call's passes stop under an exit threshold at its gate (`loop_stopping.RowStop`, `gate_stop`),
its state, schedule and compaction `loop_stopping`'s: the drivers here hand it their passes, exits and
caches (`_Passes.stopping`). A caller stopping rows by a rule of its own drives the loop's pieces itself
(`LoopPiece`)."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.core.scope import DenyList, PRNGSequenceFilter, intersect_filters, is_filter_empty

from dew import _cache
from dew.batch import sows_appended
from dew.nn.dense import captures_any_method, watched_or_owned
from dew.nn.inspection import INSPECTED

from ..attention_residuals import LayerRows, PassRead, ReadBank, SpannedRecord
from ..block_draft import VISITS_SKIPPED, CheckedPasses
from ..cross_pass import clocked, message_pass
from ..dropout import adapter_dropout
from ..kv_cache import holding, without_first
from ..kv_retention import kept_rows
from ..mixer_base import MixerBase
from ..moe import passed_with
from ..pass_rules import (
    ActiveRows,
    MemoryBank,
    PassRule,
    ResidualReads,
    SpanOffsets,
    TimedStep,
    TimeReads,
    WriteCarry,
    WriteSpec,
    active_rows,
    answers_refined,
    bank_point,
    core_read,
    draw_reads,
    evaluation_plan,
    exit_buffers,
    exits_filled,
    first_core_read,
    gradient_taps,
    initial_bank,
    later_times,
    loop_keys,
    one_row,
    over_streams,
    plan_steps,
    refuse_refined,
    relay,
    residual_reads,
    scan_left,
    split_slots,
    state_times,
    sum_slots,
    taps_read,
    taps_relayed,
    taps_stopped,
    theta_moved,
    walk,
    walked_moved,
    walked_point,
)
from ..precision import at_least_fp32
from ..programs import bound, equation_mesh, interpreted, meshed_context, scan_body, scan_counts
from ..protocols import EXIT_PASSES, EXITS, REFINEMENT, VisitDrafting
from ..qsa import pass_selection
from ..scoped import drawn_streams, split_rng, staged_scan, with_rngs
from .decoder_stack import BY_CALL, PASS_KV, WRITTEN, Loop, PassView, SharedPassView
from .layer_names import group_layers
from .layer_plan import LayerSpec, ResolvedKind
from .loop_gathering import _block_reader, _placed_passes, first_exit_apart
from .loop_stopping import (
    PassExit,
    RowStop,
    Stopped,
    Stopping,
    call_units,
    compactable,
    compacted,
    every_token,
    exit_choice,
    exit_log_distribution,
    gate_logit,
    gate_stop,
    group_axes,
    packs_documents,
    reads_rows,
    sown_switch,
    stopped_on,
    traced_once,
)
from .loop_window import counted_branch, counted_passes, cut_window, window_taken
from .spanned import grouped_pass, offloads, recomputed_pass, recorded_reads, span_reads, sub_block_runs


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
    if theta is not None and isinstance(loop.rule, PassRule):
        # A rule's input (`Loop.rule`): the pass's θ and its own parameters (`_theta`).
        theta, own = theta
        x = loop.rule.entered(injected, x, theta, own)
    elif theta is not None:
        x = injected + theta_moved(theta, x - injected)
    return x


def _stopped(value, stop):
    """`value` cut from the gradient where `stop` says: a static bool, or a traced one (a count of passes
    given per call, whose cut moves with it, `_Passes.counted_step`), passing it where false."""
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


EXIT_ENTROPY = 0.1
"""The exit objective's entropy weight β (`exit_objective`) a run that draws a fresh exit gate trains it under
where it states none: Ouro's for its first pretraining stage, which trained its gates from their
initialization, before it lowered β to 0.05 for the stages after (arXiv 2510.25741 v4, section 4.3.1 and its
training table)."""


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
    ran: jax.Array | None = None
    """Whether each pass ran under a count given per call (`sows_appended`'s `ran`); None, every pass did."""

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
                named = [view.layers(tree, cache=collection == 'cache') for view in self.views]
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
                    kept[view.stored(name)] = without_first(entries.pop(name))
                if entries:
                    kept = sows_appended(kept, entries, None if self.ran is None else self.ran[index])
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

    def layers(self, tree: Mapping, *, cache: bool = False) -> dict:
        return {**self.coda.layers(tree), **self.block.layers(tree, cache=cache)}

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


def routed_layers(loop: Loop | None, layers: int) -> int:
    """The entries a routing replay's record holds a token (`dew.nn.inputs.LayerInputs.experts`): one each
    time a layer runs, the stack's `layers` for its first pass and its coda, then each later pass's block
    where that pass keeps its own (`pass_offset`), block by block, pass by pass, then where passes exit
    before the last, each such pass's coda (`routed_exit_offset`), whatever count a call runs."""
    return len(routed_physical(loop, layers))


def routed_physical(loop: Loop | None, layers: int, steps: int | None = None) -> tuple[int, ...]:
    """The stack layer each entry of a routing record runs (`routed_layers`), in the record's order: a record
    of one entry a stack layer (an engine's that replays a layer's choice on every pass) reads as this one,
    each entry its layer's."""
    if loop is None:
        return tuple(range(layers))
    later = (loop.steps if steps is None else steps) - 1
    entries = list(range(layers))
    for first, end in loop.schedule(layers):
        entries += [*range(first, end)] * later
    if _exit_codas(loop, layers):
        entries += [*range(_coda_start(loop, layers), layers)] * later
    return tuple(entries)


def per_entry[Record: (np.ndarray, jax.Array)](record: Record, physical: Sequence[int]) -> Record:
    """A routing record `[..., entries, top_k]` with an entry each time a layer runs, `physical` the stack
    layer each runs (`routed_physical`): a record of one entry a stack layer (an engine's that replays a
    layer's choice on every pass, or one an earlier Dew recorded so) takes each entry's layer's; any other
    as it is. The one reading of a record a model replays (`CausalTransformer`) and a rollout's calls are
    packed by (`dew.objectives.rl.sessions.per_entry_routing`)."""
    layers = max(physical) + 1
    if record.ndim >= 2 and record.shape[-2] == layers != len(physical):
        return record[..., np.asarray(physical), :]
    return record


def _coda_start(loop: Loop, layers: int) -> int:
    """The first layer of the coda after the loop's last block (`Loop.schedule`)."""
    return loop.schedule(layers)[-1][1]


def _exit_codas(loop: Loop, layers: int) -> bool:
    """Whether a pass before the last runs the coda for its exit (`Loop.exiting`, a coda after the block)."""
    return loop.exiting and _coda_start(loop, layers) < layers


def routed_exit_offset(loop: Loop, layers: int, of) -> int:
    """Where a routing record keeps the coda entries of the exit of pass `of` (from 0, static or traced)
    before the last (`routed_layers`): after every later pass's blocks, each exit's after the one before."""
    later = sum((loop.steps - 1) * (stop - start) for start, stop in loop.schedule(layers))
    return layers + later + of * (layers - _coda_start(loop, layers))


def _exit_view(loop: Loop, layers: int, inputs: dict, of) -> dict:
    """The call's `inputs` as the coda of pass `of`'s exit reads them: its own routing entries in the coda's
    place (`routed_exit_offset`), where passes exit before the last; the call's own otherwise."""
    layered = inputs.get("per_layer_input")
    if layered is None or layered.experts is None or not _exit_codas(loop, layers):
        return inputs
    end = _coda_start(loop, layers)
    own = routed_exit_offset(loop, layers, of)
    return {**inputs, "per_layer_input": layered.passed(end, layers - end, own)}


def exit_offset(loop: Loop, layers: int, step: int) -> int:
    """Where pass `step`'s exit (from 0) keeps the entries of its coda, the layers after the block
    (`run_loop`'s exit states): after the later passes' own, which a shared cache's passes keep together."""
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
        # A gate on the block's output runs a cached call's coda once (`Loop.exit_at`), no exit's caching.
        entries += [(exit_offset(loop, layers, step) + start - end, start, count)
                    for step in range(loop.steps - 1) if loop.exits_at(step) for start, count in coda]
    return tuple(entries)


def _passed(module, x, bank, *, block: tuple[int, int] | None, train: bool, decode: bool, store=None,
            span_exchange: Literal["capture"] | SpannedRecord | None = None, **inputs):
    """One pass of a loop's block over `x`, reading the bank the pass before left, and the bank it leaves
    with the store it leaves: under `Loop.messages` the block a message block at a time, each block's
    summary banked (`cross_pass.message_pass`); else the block at once and no bank. The pass's layers read
    their providers' publications from a copy of `store` (the prelude's, which every pass enters with) and
    leave their own in it, one store across its message blocks, so a layer reads its provider's own pass's
    publication or the prelude's, never another pass's (row 12929)."""
    from .decoder_stages import walking_a_loop

    messages = module.loop.messages
    store = None if store is None else dict(store)
    # The block's like layers one scan a pass where the run names no layer scan, a decode's as its store
    # holds them (`_part`).
    with contextlib.nullcontext() if decode else walking_a_loop():
        if residual_reads(module.loop) is not None:
            return _read_pass(module, x, bank, block=block, train=train, decode=decode, store=store,
                              span_exchange=span_exchange, **inputs)
        if messages is None:
            return (module.stack(x, span=block, train=train, decode=decode, kv_store=store, **inputs), None,
                    store)
        def stacked(x, span, read):
            return module.stack(x, span=span, train=train, decode=decode, prior_bank=read, kv_store=store,
                                **inputs)
        return (*message_pass(module, x, bank, block or (0, module.num_layers), stacked), store)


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


def _compact_bank(module, reads: ResidualReads) -> bool:
    """Whether a residual-read loop's bank stays internal to `walk.latest` passes (no step gate, no ODE
    walk, no refinement collection), so `(entered, endpoints)` `SpanOffsets` (with optional lazy
    `PassTransition` `(gain, shift)`) and derived `pending` preserve exact FP32 arithmetic and window
    endpoint deduplication without duplicating history across scan steps."""
    return (not reads.step_gate and module.loop.walk.latest
            and not module.is_mutable_collection(REFINEMENT))


def _write_spec_for_run(module, reads: ResidualReads, run: tuple[int, int],
                        prior_writes: tuple[jax.Array, ...] | None, weights, *, periodic: bool,
                        scanned_span: bool = False) -> WriteSpec | None:
    """The write control (`WriteSpec`) of `run`'s layers, each controlled attention layer's prior (its write
    of the pass before, `prior_writes`, of every controlled layer of the loop in order; None in a first pass)
    and tables at its own heads; a `periodic` run's relative to its sub-blocks, stacked over them
    (`WriteSpec.run`). None where the loop controls no write (`ResidualReads.write_control`) or no layer of
    `run`."""
    if not reads.write_control:
        return None
    controls = module.loop_write_controls
    start, end = run
    layers = [layer for layer in range(start, end) if layer in controls]
    if not layers:
        return None
    slot_of = {layer: slot for slot, layer in enumerate(layers)}
    written = {layer: index for index, layer in enumerate(sorted(controls))}
    positions = tuple(slot_of.get(layer, -1) for layer in range(start, end))
    eps = controls[layers[0]].norm_eps
    if prior_writes is None:
        spec = WriteSpec(positions, None, None, None, eps, scanned_span=scanned_span)
    else:
        spec = WriteSpec(positions, tuple(prior_writes[written[layer]][0] for layer in layers),
                         tuple(controls[layer].read_parameters() for layer in layers), weights, eps,
                         scanned_span=scanned_span)
    return spec.run(0, reads.block_size, (end - start) // reads.block_size) if periodic else spec


def _read_pass(module, x, bank, *, block: tuple[int, int] | None, train: bool, decode: bool, store,
               span_exchange: Literal["capture"] | SpannedRecord | None = None, **inputs):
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
        grouped = grouped_pass(module, train, decode)
        runs = sub_block_runs(module, reads, span, grouped=grouped)
        # A training step's sub-blocks each one scan of their layers, as its later evaluations' read banks
        # run theirs (`_evaluated`), the decoder storing them a layer a run (`loop_spans`).
        from .decoder_stages import SCANNED_SPAN

        spanned = {"prior_bank": SCANNED_SPAN} if grouped and reads.block_size > 1 else {}
        spans = len(runs) < len(reads.sub_blocks(span))
        state, offsets, pass_writes = x, [], []
        for start, end in runs:
            opened = state
            if end - start > reads.block_size:
                ws = _write_spec_for_run(module, reads, (start, end), None, None, periodic=True)
                carried = stack(state, span=(start, end),
                                prior_bank=recorded_reads(state, reads, (start, end), writes=ws))
                state = carried.stream
                offsets.append(carried.state.written)
                if carried.state.writes is not None:
                    pass_writes.extend(carried.state.writes)
                continue
            ws = _write_spec_for_run(module, reads, (start, end), None, None, periodic=False,
                                     scanned_span=bool(spanned))
            if ws is not None:
                ran = stack(state, span=(start, end), prior_bank=ws)
                if isinstance(ran, WriteCarry):
                    state = ran.stream
                    pass_writes.extend(ran.writes)
                else:
                    state = ran
            else:
                state = stack(state, span=(start, end), **spanned)
            offsets.append(_offset(state, opened, compact=spans))
        point, compact = _joined(offsets), _compact_bank(module, reads)
        if isinstance(point, SpanOffsets) and not compact:
            point = point.materialize()
        collected_writes = tuple(w[None] for w in pass_writes) if pass_writes else None
        stream_dt = _stream_dtype(module, x)
        trajectory = None
        point_raw = point
        if reads.pass_transition:
            # The first pass runs no transition, so a fresh loop is its stock model: it seeds the trajectory
            # `H_1 = anchor + delta_1` later passes encode, and its compact offsets carry an idle transition
            # (`SpanOffsets.idly_transitioned`), so a scan's carry is alike across passes while
            # `_dedup_window_passes` drops `(gain, shift)` from its saved history.
            wide = at_least_fp32(stream_dt)
            p_sum = point.total() if isinstance(point, SpanOffsets) else jnp.sum(point, axis=0)
            trajectory = (x.astype(wide) + p_sum.astype(wide)).astype(stream_dt)[None]
            if isinstance(point, SpanOffsets):
                point = point.idly_transitioned(module.loop_transition.bottleneck, reads.read_at.rows,
                                                stream_dt)
        bank = initial_bank(reads, point, stream_dt, keep_pending=not (compact and spans),
                            writes=collected_writes, trajectory=trajectory)
        return first_core_read(module, reads, x, point_raw, state), bank, store
    point, weights = bank
    state, offsets = _evaluated(module, reads, x, point, weights, span, stack, span_exchange=span_exchange)
    return state, offsets, store


def _evaluated(module, reads: ResidualReads, a, incoming, weights, span: tuple[int, int], stack, *,
               span_exchange: Literal["capture"] | SpannedRecord | None = None):
    """One later evaluation of the block `span` from its input `a` at the point `point` (`[blocks, B, S, D]`,
    a pass's offsets) under the reads' row `weights`: the stream starts at the anchor (`a`, moved by its
    shift where the reads hold one, `TimeReads.anchor_shift`) plus `previous_weight` times the point's sum,
    and each layer runs on it plus its read's departure (`DepthAttention.anchored`) over its sources, the
    shift it was handed, as its input's dtype kept it, taken back off its output, so the stream keeps the
    layer's own update. Its state, `a` plus every layer's update, and its sub-blocks' offsets in at least
    float32. Its routers read the reads' row weights on their rows of change (`Loop.router_deltas`),
    whoever evaluates it: a pass, a refined query. Outside training its weights run over the rows they reach
    (`pass_rules.active_rows`), a token's own where its time is (a packed document's): its controls' tables
    mixed at each token's run alone (`pass_rules.mixed_table`), its reads' and routers' cut to the one run
    every token reads (`pass_rules.weighed_rows`)."""
    if not stack.keywords["train"]:
        weights = active_rows(weights, reads.read_at.active_rows, reads.read_at.knot_rows)
    with passed_with(weights if module.loop.router_deltas else None):
        return _evaluation(module, reads, a, incoming, weights, span, stack, span_exchange=span_exchange)


def _evaluation(module, reads: ResidualReads, a, incoming, weights, span: tuple[int, int], stack, *,
                span_exchange: Literal["capture"] | SpannedRecord | None = None):
    """`_evaluated`'s evaluation, under its routers' weights."""
    from ..attention_residuals import partial_offset

    first, _ = span
    entry = _pass_entry(module, reads, a, incoming, weights)
    prior_writes, last, shifted_anchor = entry.writes, entry.last, entry.shifted_anchor
    layers = module.loop_reads
    grouped = grouped_pass(module, stack.keywords["train"], stack.keywords["decode"])
    runs = sub_block_runs(module, reads, span, grouped=grouped)
    spans = len(runs) < len(reads.sub_blocks(span))
    # A lone sub-block's first layer enters through its own read. Only its remaining layers can share
    # a body, whereas a scan across sub-blocks repeats the whole period, even a period of one layer.
    scan_tail = grouped and reads.block_size - 1 > 1
    saved = iter(span_exchange.bundles) if isinstance(span_exchange, SpannedRecord) else iter(())
    state = entry.entered
    finished, written, pass_writes = [], [], []
    for start, end in runs:
        opened = state
        sources = (shifted_anchor, *last, *finished)
        if end - start > reads.block_size:
            # Endpoints include lone sub-blocks, but only scans save a bundle for the reverse.
            replay = None
            if isinstance(span_exchange, SpannedRecord):
                lo, hi = (start - first) // reads.block_size, (end - first) // reads.block_size
                replay = (span_exchange.endpoints[lo:hi], next(saved))
            ws = _write_spec_for_run(module, reads, (start, end), prior_writes, weights, periodic=True)
            spanning = span_reads(module, reads, span, (start, end), sources, state, weights,
                                   capture=span_exchange == "capture", replay=replay, writes=ws)
            carried = stack(state, span=(start, end), prior_bank=spanning)
            state = carried.stream
            finished += split_slots(carried.state.finished) if end < span[1] else ()
            written.append(carried.state.written)
            if carried.state.writes is not None:
                pass_writes.extend(carried.state.writes)
            continue
        for layer in range(start, start + 1 if scan_tail else end):
            values = sources if layer == start else (*sources, partial_offset(state, opened))
            keys = loop_keys(module, reads, reads.source_slots(span, layer))
            applied = layers[layer - first].shifted(state, values, weights, keys)
            passed = _pass_read(module, reads, span, layer, (sources, opened, weights), applied)
            layer_ws = _write_spec_for_run(module, reads, (layer, layer + 1), prior_writes, weights,
                                           periodic=False)
            # The layer's read with its write control beside it, either alone, or neither.
            if passed is not None and layer_ws is not None:
                passed = dataclasses.replace(passed, write_slot=layer_ws.slot(0))
            bank = layer_ws if passed is None else passed
            # A layer reading nothing and writing uncontrolled runs as its owner's stack runs it, which a
            # stack taking no bank (a DiT's, a U-Net stage's) runs too.
            layered = stack if bank is None else functools.partial(stack, prior_bank=bank)
            out = layered(applied.shifted, span=(layer, layer + 1))
            if isinstance(out, WriteCarry):
                out, layer_w = out.stream, out.writes
                pass_writes.extend(layer_w)
            state = applied.unshifted(out)
        if scan_tail:
            sites = layers[start + 1 - first:end - first]
            keys = loop_keys(module, reads, reads.source_slots(span, start + 1))
            tail_ws = _write_spec_for_run(module, reads, (start + 1, end), prior_writes, weights,
                                          periodic=False)
            bank = ReadBank.over(sources, opened, weights, start + 1, sites, keys,
                                 module.loop_mid_reads[start + 1 - first:end - first],
                                 differential=reads.differential_attention, writes=tail_ws)
            out = stack(state, span=(start + 1, end), prior_bank=bank)
            if isinstance(out, WriteCarry):
                state = out.stream
                pass_writes.extend(out.writes)
            else:
                state = out
        finished.append(state - opened)
        written.append(_offset(state, opened, compact=spans))
    new_writes = tuple(w[None] for w in pass_writes) if pass_writes else None
    return _write_offsets(module, reads, entry.point, entry.lanes, entry.anchor, entry.entered, state,
                          _joined(written), weights, defer=entry.defer, keep_pending=entry.keep_pending,
                          transition_summary=entry.summary(reads), new_writes=new_writes)


class _PassEntry(NamedTuple):
    """What a pass enters with (`_pass_entry`): the stream's dtype and whether its bank holds compact
    offsets; the point it reads (its wide slots where compact offsets feed an ungated read), their sum and
    the memory lanes it reads; the anchor, shifted where its reads say, and the stream it enters at; the
    sources its first sub-block reads beside the anchor; and what the bank carries on: whether it defers
    its offsets and keeps its pending total, its writes and its trajectory."""

    stream: jnp.dtype
    compact: bool
    point: jax.Array | tuple[jax.Array, ...]
    point_sum: jax.Array
    lanes: jax.Array | None
    anchor: jax.Array
    shifted_anchor: jax.Array
    entered: jax.Array
    last: tuple
    defer: bool
    keep_pending: bool
    writes: tuple[jax.Array, ...] | None
    trajectory: jax.Array | None

    def summary(self, reads: ResidualReads) -> jax.Array | None:
        """What a pass transition encodes of the pass before (`PassTransition`), in at least fp32: its
        trajectory's first where the bank keeps one, else the stream it ended at; None without one."""
        if not reads.pass_transition:
            return None
        wide = at_least_fp32(self.anchor.dtype)
        if self.trajectory is not None:
            return self.trajectory[0].astype(wide)
        return self.anchor.astype(wide) + self.point_sum.astype(wide)


def _pass_entry(module, reads: ResidualReads, a, incoming, weights) -> _PassEntry:
    """What a pass of `module` enters with (`_PassEntry`) from the stream `a` and the bank `incoming`
    under its routers' `weights`."""
    stream = _stream_dtype(module, a)
    compact = _compact_bank(module, reads)
    if reads.memory_lanes and not isinstance(incoming, MemoryBank):
        incoming = initial_bank(reads, incoming, stream, keep_pending=not compact)
    banked = isinstance(incoming, MemoryBank)
    raw_in = incoming.point if banked else incoming
    # Wide FP32 offset slots, made once where `raw_in` is compact and `step_gate=False`, so every consumer
    # (memory update, `previous_weight`, read sources, and `core_read`) sums its cotangents in FP32 before
    # rounding back to BF16 endpoints.
    point_in = (raw_in.slots() if isinstance(raw_in, SpanOffsets) and not reads.step_gate
                else bank_point(incoming))
    point_sum = sum_slots(point_in) if isinstance(point_in, tuple) else jnp.sum(point_in, axis=0)
    lanes = None
    if banked and reads.memory_lanes:
        if reads.memory_written:
            lanes = incoming.lanes
        else:
            pending_total = point_sum if incoming.pending is None else incoming.pending[0]
            lanes = module.loop_memory.update(incoming.lanes, pending_total, reads.memory_weights(weights))
    anchor = a.astype(stream)
    shifted_anchor = anchor
    if isinstance(reads.read_at, TimeReads) and reads.read_at.anchor_shift:
        shifted_anchor = anchor + module.loop_shift(over_streams(weights, anchor.ndim)).astype(stream)
    # The weight the stream gives the point, as the stream's dtype holds it, as each read weighs it.
    held = jnp.asarray(np.asarray(reads.previous_weight, stream), stream)
    last = (tuple(slot.astype(stream) for slot in point_in) if isinstance(point_in, tuple)
            else split_slots(point_in, stream))
    if lanes is not None:
        last += (module.loop_memory.read(lanes, weights).astype(stream),)
    entered = shifted_anchor + held * point_sum.astype(stream)
    if reads.bridge_init is not None:
        # The entry moved toward the pass before's end, aligned, by its knots' gate (`LoopBridge`).
        wide = at_least_fp32(anchor.dtype)
        end = anchor.astype(wide) + point_sum.astype(wide)
        gate, aligned = module.loop_bridge(end, over_streams(weights, anchor.ndim), stream)
        entered = (entered.astype(wide) + gate * (aligned - anchor.astype(wide))).astype(stream)
    return _PassEntry(stream, compact, point_in, point_sum, lanes, anchor, shifted_anchor, entered, last,
                      compact and isinstance(raw_in, SpanOffsets),
                      incoming.pending is not None if banked else not compact,
                      incoming.writes if banked else None, incoming.trajectory if banked else None)


def _pass_read(module, reads: ResidualReads, span: tuple[int, int], layer: int, read, applied
               ) -> PassRead | None:
    """What `layer` reads of its read beside its shifted input (`PassRead`): the shift `applied`, its
    feed-forward's read (`ResidualReads.sublayers`) of `read`'s sources and its sub-block's partial offset
    from the stream it opened at, under its row weights, as a read bank's layers take theirs (`ReadBank`),
    through its site's own call where a watch, a provider or a quantization takes it (`watched_or_owned`),
    and whether its mixer differences against the stream before it (`differential_attention`); None where
    it reads none of it."""
    if not (reads.sublayers or reads.differential_attention):
        return None
    if not reads.sublayers:
        return PassRead(applied, differential=True)
    sources, opened, weights = read
    site = module.loop_mid_reads[layer - span[0]]
    keys, called = loop_keys(module, reads, reads.source_slots(span, layer, mid=True)), watched_or_owned(site)
    # A site's own call cuts its tables to the rows its weights state, as its bank's read has them cut.
    weights, tables = ((weights, site.read_parameters(keys)) if called
                       else site.weighed_parameters(weights, keys))
    bank = ReadBank(sources, opened, weights, LayerRows(tables), layer,
                    site.anchored, site.norm_eps, site.scaled)
    return PassRead(applied, bank, tables, reads.differential_attention, site if called else None)


def _write_offsets(module, reads, point, lanes, anchor, entered, state, offsets, weights, *,
                   defer: bool = False, keep_pending: bool = True, transition_summary=None,
                   new_writes: tuple[jax.Array, ...] | None = None):
    """The gate and optional pass-boundary transition move the offsets before `core_read` and memory
    updates."""
    raw_offsets = offsets
    if reads.step_gate:
        point_fp32 = point.materialize() if isinstance(point, SpanOffsets) else point
        offsets_fp32 = offsets.materialize() if isinstance(offsets, SpanOffsets) else offsets
        change = offsets_fp32 - point_fp32
        gate = module.loop_step_gate(entered, jnp.sum(change, axis=0), weights)
        offsets_fp32 = point_fp32 + gate[None] * change
        state = (anchor + jnp.sum(offsets_fp32, axis=0).astype(anchor.dtype)).astype(state.dtype)
        active_offsets = offsets_fp32
        stored = offsets_fp32
    else:
        state = state + (anchor - entered).astype(state.dtype)
        if defer and isinstance(raw_offsets, SpanOffsets):
            # Keep compact BF16 `SpanOffsets` across `core_read` instead of holding materialized FP32
            # slot tuples alive until `loop_memory` computes `total` (`SpanOffsets.total()`).
            active_offsets = raw_offsets
            stored = raw_offsets
        else:
            active_offsets = (raw_offsets.materialize() if isinstance(raw_offsets, SpanOffsets)
                              else raw_offsets)
            stored = active_offsets
    new_trajectory = None
    if reads.pass_transition:
        wide = at_least_fp32(state.dtype)
        summary = (transition_summary if transition_summary is not None
                   else anchor.astype(wide) + (sum_slots(point) if isinstance(point, tuple)
                                               else jnp.sum(point, axis=0)))
        if defer and isinstance(stored, SpanOffsets):
            delta_sum = stored.total()
            # The pass decodes what its window keeps to decode again in reverse (`loop_window`): the
            # bottleneck in the stream's dtype and the row weights in at least float32, as wide as they
            # came, so the replay restores this primal (a float64 loop's weights of 1/3 kept in float32
            # restored another).
            transition = module.loop_transition.encode(summary, delta_sum, weights, state.dtype).astype(
                state.dtype)
            dg_tanh, shift = module.loop_transition.decode(transition, weights, state.dtype)
            w_stored = jnp.asarray(weights.whole if isinstance(weights, ActiveRows) else weights, wide)
            stored = stored._replace(gain=dg_tanh[None], shift=shift[None], transition=transition[None],
                                     transition_weights=w_stored)
            active_offsets = stored
        else:
            offsets_fp32 = (active_offsets.materialize() if isinstance(active_offsets, SpanOffsets)
                            else jnp.stack(active_offsets, axis=0) if isinstance(active_offsets, tuple)
                            else active_offsets)
            delta_sum = jnp.sum(offsets_fp32, axis=0)
            dg_tanh, shift = module.loop_transition(summary, delta_sum, weights, state.dtype)
            revised = offsets_fp32 + dg_tanh[None] * offsets_fp32
            revised = revised.at[-1].add(shift)
            active_offsets = revised
            stored = revised
        state_delta = dg_tanh * delta_sum + shift
        state = state + state_delta.astype(state.dtype)
        # Accumulate HelixLoop §3.3 trajectory: H_r = H_{r-1} + committed_delta_r.
        committed_delta = delta_sum + state_delta
        new_trajectory = (summary.astype(wide) + committed_delta).astype(state.dtype)[None]
    needs_total = lanes is not None and (reads.memory_written or keep_pending)
    if reads.core_read and needs_total and isinstance(active_offsets, SpanOffsets):
        # Share one FP32 `.slots()` tuple across `core_read` and `loop_memory`/`pending` so their reverse
        # cotangents accumulate in FP32 before narrowing back to BF16 endpoints (test_residual_reads:1851).
        active_offsets = active_offsets.slots()
    if reads.core_read:
        state = core_read(module, reads, anchor, point, active_offsets, state, weights)
    if lanes is not None:
        if reads.memory_written or keep_pending:
            total = (active_offsets.total()[None] if isinstance(active_offsets, SpanOffsets)
                     else sum_slots(active_offsets)[None] if isinstance(active_offsets, tuple)
                     else jnp.sum(active_offsets, axis=0, keepdims=True))
            if reads.memory_written:
                lanes = module.loop_memory.update(lanes, total[0], reads.memory_weights(weights))
            pending = total if keep_pending else None
        else:
            pending = None
        return state, MemoryBank(stored, lanes, pending, new_writes, new_trajectory)
    if new_writes is not None or new_trajectory is not None:
        empty_lanes = jnp.zeros((0, *anchor.shape), anchor.dtype)
        return state, MemoryBank(stored, empty_lanes, None, new_writes, new_trajectory)
    return state, stored


def _offset(state, opened, *, compact: bool) -> jax.Array | SpanOffsets:
    """A sub-block's offset `[1, ...]`, its end state less its start state, in at least float32; `compact`,
    the two it is taken of, as a scan of the sub-blocks beside it leaves theirs (`SpanOffsets`)."""
    if compact:
        return SpanOffsets(opened[None].astype(state.dtype), state[None])
    wide = at_least_fp32(state.dtype)
    return (state.astype(wide) - opened.astype(wide))[None]


def _joined(runs: Sequence[jax.Array | SpanOffsets]) -> jax.Array | SpanOffsets:
    """A pass's sub-blocks' offsets from those of its `runs`, each opened where the one before it ended."""
    if len(runs) == 1:
        return runs[0]
    held = [run for run in runs if isinstance(run, SpanOffsets)]
    if len(held) == len(runs):
        return SpanOffsets(held[0].entered, jnp.concatenate([run.endpoints for run in held]),
                           tuple(bundle for run in held for bundle in run.bundles))
    return jnp.concatenate([run.materialize() if isinstance(run, SpanOffsets) else run for run in runs])


def _read_weights_at(reads: ResidualReads, tau, segments) -> jax.Array:
    """Time reads' weights over their knots at `tau`: a scalar's `[knots]`, a row's `[B]` as `[B, 1, knots]`,
    or each packed example's `[B, slots]` at its tokens' `segments` `[B, S]` (a token's slot its document's
    number) as `[B, S, knots]`, so no read's parameters are formed a token before the read. A token's time
    is its slot's selected by a one-hot over the row's few slots, exact and local to its row: no gather,
    which a partitioner lowers to an all-to-all where the times and the tokens are placed apart. The times in
    at least float32, a wider time's own (a float64 twin's)."""
    if isinstance(tau, TimedStep):
        # A shortcut names tokens: row coordinates take a singleton token axis before a row time broadcasts.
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


def refined_point(first: jax.Array, last: jax.Array, at: jax.Array) -> jax.Array:
    """Z_τ = (1 - τ) X + τ Y, between a walk's first pass's offsets `first` (X) and its last estimate's `last`
    (Y), each `[blocks, B, *tokens, ...]` (`[blocks, B, *tokens, M, D]` a multi-stream residual's, a write's
    `[1, B, *tokens, H, d]`), at the times `at`, one scalar's, a row's `[B]` or a token's `[B, *tokens]`, laid
    over the leading axes they name, both ends cut from the gradient: the point a refined query evaluates the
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
    if model.opens_store:
        raise ValueError("a refined query runs the block alone, its layers reading no publication the "
                         "prelude left: a decoder whose layers publish keys, values or selections is refused")
    held = _block_reader(model, decode=False) if train else None

    def query(module, x, inputs, store, tau, segments):
        del store  # The block alone runs, reading no publication.
        point = offsets
        if held is not None:
            # Each offset lies as the anchor's tokens; replicated as a scalar time it copied every shard's.
            spec = jax.typeof(x).sharding.spec
            placed = jax.sharding.PartitionSpec(None, *spec.partitions)
            point = jax.tree.map(lambda leaf: jax.sharding.reshard(leaf, placed), offsets)
        weights = _read_weights_at(reads, tau, segments)
        stack = functools.partial(module.stack, train=train, decode=False, kv_store=None, **inputs)
        written = _evaluated(module, reads, x, point, weights, loop.span(module.num_layers), stack)[1]
        return written if isinstance(point, MemoryBank) else bank_point(written)

    return _placed_passes(model, query, anchor, inputs, None, (tau, segments), held, train=train)


def refuse_unexiting_reads(loop: Loop, owner: str) -> ResidualReads:
    """Refuse a loop `owner` does not run: its stack loops by residual reads alone (`ResidualReads`), exits
    at its last pass alone, reads its layers where they lie (no exits, exit gate or gathering), reads its
    sources once a layer, which their attention reads as it is (no sublayers or differential attention),
    and passes its later passes nothing its first left (a decoder's shared selection or first pass's keys).
    Its residual reads otherwise, classified once for the stack's setup (`pass_rules.read_modules`)."""
    reads = residual_reads(loop)
    if reads is None:
        raise ValueError(f"{owner} loops its layers by residual reads (Loop(rule=ResidualReads(...)))")
    if loop.exiting or loop.gathered is True:
        raise ValueError(f"{owner}'s loop exits at its last pass alone and reads its layers where they lie: "
                         "no exits, exit_gate or gathered")
    if reads.sublayers or reads.differential_attention:
        raise ValueError(f"{owner}'s blocks read their loop's sources once a layer, which their attention "
                         "reads as it is: no sublayers or differential_attention")
    if loop.share_selection or loop.pass_kv_window is not None:
        raise ValueError(f"{owner}'s later passes read nothing its first pass leaves them, a decoder's "
                         "attention's: no share_selection or pass_kv_window")
    return reads


def _exit_state(model, x, step: int, *, train: bool, decode: bool, store=None, **inputs):
    """A loop's pass `step`'s exit state (from 0): its output, or the coda run on it in the pass's own
    cache (`exit_offset`), its layers reading the pass's publications (`store`, a copy)."""
    loop, layers = model.loop, model.num_layers
    _, end = loop.span(layers)
    if end == layers:
        return x
    view = PassView(exit_offset(loop, layers, step), end, layers - end)

    def pass_coda(module, x):
        return _part(module, x, span=(end, layers), train=train, decode=decode,
                     kv_store=None if store is None else dict(store), **inputs)

    coda = nn.map_variables(pass_coda, mapped_collections=WRITTEN, trans_in_fn=view.inside,
                            trans_out_fn=view.outside, mutable=True)
    return coda(model, x)


@runtime_checkable
class _LayerSpecProvider(Protocol):
    """Unbound backbone exposing layer specs and KV sharing without requiring a Flax scope."""

    @property
    def per_layer_types(self) -> Sequence[str]: ...

    @property
    def layer_mixer(self) -> MixerBase: ...

    @property
    def kv_sharing(self) -> Mapping[int, int]: ...

    @property
    def num_layers(self) -> int: ...

    @property
    def loop(self) -> Loop | None: ...

    def layer_kinds(self, types: Sequence[str]) -> dict[str, ResolvedKind]: ...

    def layer_specs(
        self, types: Sequence[str], kinds: dict[str, ResolvedKind], mixer_spec: MixerBase
    ) -> Sequence[LayerSpec]: ...


def _coda_reads_block(model, span: tuple[int, int] | None = None) -> bool:
    """Whether a layer after a loop's block reads what a layer of the block publishes (`kv_store`): a
    sharing layer after it whose provider (`kv_sharing`) lies in the block, or a layer after it reading a key
    whose last writer before it, from the block's start, lies in the block (`MixerBase.publications`: CSA2's
    Reindex reading the entries a Full layer wrote, a Reuse layer the selection a Reindex layer wrote).
    Its coda then reads the last pass's publications, as the unlooped stack's reads its provider's
    (`_Passes.fixed` traces that pass unrolled); a coda reading none, or only what it writes itself, drops
    them across the passes' scan."""
    if model.scope is None:
        if not isinstance(model, _LayerSpecProvider):
            return False
        types = model.per_layer_types
        specs = model.layer_specs(types, model.layer_kinds(types), model.layer_mixer)
        if not any(spec.provider is not None for spec in specs):
            return False
        default_mixer = model.layer_mixer
    else:
        if not model.provides:
            # No layer publishes, so no coda reads a publication (a DiT's blocks, a U-Net's transformers).
            return False
        specs, default_mixer = model.specs, model.mixer
    # The block `span`, else the loop's last (`Loop.schedule`).
    if span is not None:
        first, end = span
    else:
        assert model.loop is not None
        first, end = model.loop.schedule(model.num_layers)[-1]
    providers = model.kv_sharing
    if any(first <= providers.get(layer, -1) < end for layer in range(end, model.num_layers)):
        return True
    written: dict[str, int] = {}
    for layer in range(first, model.num_layers):
        mixer = specs[layer].kind.mixer or default_mixer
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
    names no layer scan (`decoder_stages.walking_a_loop`): unrolled, a looped decoder's step traced, lowered
    and compiled every layer of every part, and of every pass again (rows 16223, 16551). A decode's layers run
    as its store holds them (`decoder_stages.scanned`)."""
    from .decoder_stages import walking_a_loop

    with contextlib.nullcontext() if decode else walking_a_loop():
        return model.stack(x, decode=decode, **stack)


def run_loop(model, x, *, train: bool, decode: bool, passes=None, driven: Driven | None = None,
             refining=None, piece: LoopPiece | None = None, **inputs):
    """Run the prelude, the loop's scheduled blocks and the coda. A dynamic pass count selects iterations of
    one program, shared by all devices. Inference may instead run one piece at a time so the caller can stop
    individual rows. The walk publishes intermediate exits when requested. A refinement time known in
    advance asks the last pass to publish its field estimate too. Queries that depend on the scored exits
    read the same matrices later. Each part runs as `_part`; a counted first exit's taps (`_first_exit`)
    relayed to the caller that opened `relaying` over `model`."""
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
    if loop is None:
        return model.stack(x, train=train, decode=decode, **inputs)
    if passes is not None:
        passes = _refuse_count(model, passes, decode=decode)
    if loop.blocks is not None and (decode or driven is not None):
        raise ValueError("a loop over several blocks runs uncached and its blocks' own passes: a decode "
                         "cache keeps one block's passes (`pass_entries`), and a caller drives one block's")
    if (loop.exit_threshold is not None and loop.exit_at == "block" and loop.steps > 1
            and _coda_reads_block(model)):
        raise ValueError("a gate on the block's output runs the coda once over its tokens' exiting states, "
                         "each exiting pass's publications its own: a coda reading the block's exits at the "
                         "coda (Loop.exit_at='coda')")
    valid, heads, *_ = units = call_units(inputs)
    layers, gathered = model.num_layers, _block_reader(model, decode=decode)
    # The publications (`kv_store`) every part enters with: the layers before a block write theirs into it,
    # and a block's last pass leaves the store every part after it reads (`_passed`): a provider's lifetime
    # its part's and every part after it.
    left, end, taps = {} if model.opens_store else None, 0, None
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
                          refining=refining, repeated=span, block=index, units=units)
            x = run.ran(module, x, passes)
            return x, run.exited, run.left, run.stopped, run.first_exit

        x, exited, held, stopped, first_exit = _placed_passes(
            model, every_pass, x, inputs, left, (passes, refining), gathered, train=train)
        if first_exit is not None:
            # The first pass's exit, outside the passes and their region (`first_exit_apart`).
            state, published = first_exit
            taps = _first_exit(model, state, left if published is None else published, passes=passes,
                               train=train, **inputs)
        left = left if held is None else dict(held)
        if loop.reinject and driven is None:
            x = model.norm(x)
    if loop.exit_gate and loop.exit_at == "block":
        # The last pass's gate reads its block output as every earlier pass's does (`gate_logit`).
        _final_gate(model, model.exit_states(x), valid, heads)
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
        # The coda reads its own parameters directly: through the exit's taps, the step's temporaries grew by
        # far more than the zero gradient of its layers the exit's skipped branch writes.
        x = _part(model, x, span=(end, layers), train=train, decode=decode,
                  kv_store=None if left is None else dict(left), **inputs)
    if loop.exit_gate and loop.exit_at == "coda":
        _final_gate(model, model.exit_states(x), valid, heads)
    relay(model, taps)
    return handed_on(x) if handing and not at_block else x


class PassCarry(NamedTuple):
    """A loop's walk between two of its passes, which a caller running them one call each hands from one
    piece to the next (`LoopPiece`): the block's state `x`; its bank (a residual-read loop's offsets, a
    message loop's summaries, a driven loop's carry; None where it keeps none); the block's input
    `injected`; the publications every later pass enters with (`_Passes.prelude`, `store`), and those the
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
            start, store = 0, {} if model.opens_store else None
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
        return PassCarry(x, bank, run.injected, run.prelude, run.left, run.first_offsets)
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


def _integrates(plan) -> bool:
    """Whether a walk of `plan`'s evaluations, any prefix of its loop's, moves an integration's state."""
    return any(evaluation.moves != "estimate" for evaluation in plan)


def count_refusal(loop: Loop, *, known: bool = False) -> str | None:
    """Why a count of passes given per call cannot run `loop`'s (`run_loop`'s `passes`, a served request's
    `loop_passes`), a cached call's count `known` as it traces (a draft's) among them; else None."""
    if loop.euler and not known:
        return ("an Euler loop moves its state by a share of its steps every pass (`Loop.euler`), which "
                "fewer passes leave short of the block's output: only a cached call's first (a draft's) do")
    if loop.exit_threshold is not None or loop.blocks is not None:
        return ("a count of passes given per call runs that many of one block's passes: not under an exit "
                "threshold, which chooses each token's, or over several blocks")
    return None


def model_count_refusal(model, *, decode: bool = False, known: bool = False) -> str | None:
    """Why `model` cannot run a caller-supplied pass count (`_refuse_count`, validation setup):
    either `count_refusal(model.loop)` or a coda reading publications of the looped block."""
    if (refusal := count_refusal(model.loop, known=known)) is not None:
        return refusal
    if not decode and model.loop.walk.latest and _coda_reads_block(model):
        return ("a count of passes given per call runs its passes under one scan, which leaves no "
                "publication of its last pass for the layers after the block, which read one")
    return None


def _refuse_count(model, passes, *, decode: bool):
    """A count of passes given per call (`run_loop`'s `passes`, a `CheckedPasses`' own), refused where one
    scan of every pass cannot run it (`_Passes.counted_step`), or a cached call's first passes (a draft's)."""
    passes, floor = (passes.counts, passes.floor) if isinstance(passes, CheckedPasses) else (passes, 1)
    loop, known = model.loop, decode and type(passes) is int
    if known and not 1 <= passes <= loop.steps:
        raise ValueError(f"a cached call runs from 1 to the loop's {loop.steps} passes, got {passes}")
    if (refusal := count_refusal(loop, known=known)) is not None:
        raise ValueError(refusal)
    # A traced count records a drafter's taps where its request was checked no fewer (`CheckedPasses`).
    fewest = _drafted_passes(model) if model.is_mutable_collection('prediction_inputs') else 1
    if (passes < fewest) if type(passes) is int else (fewest > 1 and not (decode and floor >= fewest)):
        raise ValueError(VISITS_SKIPPED)
    # Its first passes run as every pass does (`fixed`), a sampled walk's as its walk runs them (`sampled`).
    if known or (not loop.walk.latest and type(passes) is int):
        return passes
    if captures_any_method(model):
        raise ValueError("a count of passes given per call switches each pass on it, which returns no "
                         "method's non-array: capture the modules' calls (capture_intermediates=True)")
    # A cached call and a sampled walk carry the last counted pass's publications (`counted_passes`).
    if (refusal := model_count_refusal(model, decode=decode, known=known)) is not None:
        raise ValueError(refusal)
    return passes


def _refuse_refining(model, *, decode: bool, driven: Driven | None) -> None:
    """Refuse a forward's refined query (`run_loop`'s `refining`) of a loop that answers none
    (`answers_refined`), or outside a call of its one block's own passes that sows it."""
    refuse_refined(model.loop)
    if decode or driven is not None or model.loop.blocks is not None or model.opens_store:
        raise ValueError("a forward's refined query runs the one block's own passes, its layers reading no "
                         "publication: not in decode, under driven passes, a loop of blocks or a decoder "
                         "whose layers publish keys, values or selections")
    if not model.is_initializing() and not model.is_mutable_collection(REFINEMENT):
        raise ValueError("a forward's refined query sows its estimate into REFINEMENT, which the call opens "
                         "none of (mutable=[REFINEMENT])")


def _final_gate(model, states: jax.Array, valid: jax.Array | None, heads: jax.Array | None) -> None:
    """The last pass's exit-gate logit of its normed exit `states` (`gate_logit`, pooled and placed as every
    earlier pass's), sown into `exits` after theirs."""
    logit = gate_logit(model, states, valid, heads)
    if not model.is_initializing():
        model.sow(EXITS, 'logits', logit)


def _first_exit(model, x, store, *, passes, train: bool, **inputs) -> dict | None:
    """The first pass's exit run once after the passes (`first_exit_apart`) from its state `x` over the
    publications `store`, its coda in its own collections, sown as `_Passes.sown` sows an exit: stopped where
    the cut stops it (`counted_branch`). Under a count given per call (`passes`) it runs where a later pass
    ran (`ran`, sown beside it), switched as a counted pass is (`_Passes.counted_step`): a skipped branch
    hands its carry on, its state and sows zero, the exit's parameters read through taps (`gradient_taps`),
    which it returns for what reads them after it (`run_loop`); None without a count."""
    loop, layers = model.loop, model.num_layers
    ran, count = (None, loop.steps) if passes is None else (passes > 1, passes)
    x = _stopped(x, loop.backprop_steps is not None and count > loop.backprop_steps)
    inputs = _exit_view(loop, layers, inputs, 0)  # Its coda reads the first pass's exit's routing entries.

    def exited(module, x):
        return module.exit_states(_exit_state(module, x, 0, train=train, decode=False, store=store, **inputs))

    if ran is None:
        output, taps = exited(model, x), None
    else:
        end = loop.span(layers)[1]
        taps = gradient_taps(model, (PassView(exit_offset(loop, layers, 0), end, layers - end),))

        def run(module, carry):
            held, tapped = carry
            return held, taps_read(exited, tapped)(module, held), taps_relayed(tapped)

        def switched(module, carry):
            # A skipped exit's state the switch's zero, of the shapes its run traced to.
            return sown_switch(jnp.asarray(ran, jnp.int32), (lambda module, carry: (carry[0], None, carry[1]),
                                                             run), module, carry)

        _, output, taps = taps_stopped(switched, taps)(model, (x, taps))
    if not model.is_initializing():
        model.sow(EXITS, 'states', model.head_states(output))
        if ran is not None:
            model.sow(EXITS, 'ran', ran)
    return taps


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
    """The prelude's publications every pass enters with (`_passed`), a later one with the first's
    selections beside them where the passes share them (`hand_selections`); None where none publishes."""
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
    """Whether the block's first pass or its exit coda drew from a stream of the call's (`ran`, `_draws`,
    `drawn_streams`; row 17710), which every later pass then draws from by logical pass."""
    pass_rngs: dict[str, jax.Array] | None = None
    """Pre-split `[loop.steps - 1, 2]` keys per non-`params` stream (`[step - 1, 0]` exit coda,
    `[step - 1, 1]` block) so fixed, unrolled, and window drivers match per logical pass (row 17710)."""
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
    first_exit: tuple | None = None
    """What the first pass's exit run after the passes reads (`_first_exit`): its state, and the publications
    it left where the coda reads the block's (`_coda_reads_block`), else None."""
    units: tuple = ()
    """The call's real tokens, documents and their most a row (`loop_stopping.call_units`), derived once."""
    exits_apart: bool = dataclasses.field(init=False)
    """Whether the first pass's exit runs after the passes (`first_exit_apart`, a call keeping no cache)."""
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
    gate's (`gate_stop`)."""
    compacts: bool = dataclasses.field(init=False)
    """Whether a stopping pass runs over the rows still looping alone where its call allows (`compactable`,
    `compacted`)."""

    def __post_init__(self):
        self.units = self.units or call_units(self.inputs)
        model, loop = self.model, self.loop
        self.span = loop.span(model.num_layers) if self.repeated is None else self.repeated
        self.shared = SharedPassView(self.span) if loop.shared_cache else None
        self.exits_apart = first_exit_apart(loop) and not self.decode
        self.exiting = loop.exiting and not self.exits_apart
        # A pass recomputed whole whatever the rung, its spans' endpoints kept (`spanned.recomputed_pass`).
        self.run_block = (recomputed_pass(self.pass_block, model) if loop.checkpoints and not self.decode
                          else self.pass_block)
        self.exit_states = (self.exiting and loop.exit_threshold is not None
                            and not model.is_mutable_collection(EXITS))
        self.gates_block = loop.exit_gate and loop.exit_at == "block"
        # Inference under a threshold stops its passes where every real token has exited: scoring, and a
        # cached call whose passes share a cache and whose gate reads the block, its rows' caches their
        # exiting passes' (`stopping`); over per-pass caches every pass runs (`Loop` doc).
        gated = self.exit_states and (not self.decode or (loop.shared_cache and self.gates_block))
        self.stops = not self.train and loop.steps > 1 and gated
        self.halt = gate_stop(loop) if self.stops else None
        # Scoring that stops runs a pass over its documents still looping alone where its call allows
        # (`compactable`): a decision model's scoring opens the exit passes alone
        # (`DecisionModel.exit_logits`), sown once over every row after the passes.
        self.compacts = self.stops and not self.decode
        if loop.exit_gate and loop.exit_by == "row":
            # A row's gate pools each of its documents' tokens: whole-document scoring's (`Loop.exit_by`).
            coordinates = (None if (metadata := self.inputs.get('attention_metadata')) is None
                           else metadata.coordinates)
            if self.decode or (coordinates is not None and coordinates.max_segments > 1
                               and not packs_documents(coordinates)):
                raise ValueError("a row's exit gate pools each of its documents' tokens, which in decode are "
                                 "the tokens so far and in a row whose documents continue one another or end "
                                 "in a tail of targets no document's alone: exit by token there "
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
        return self.units[0]

    @property
    def heads(self) -> jax.Array | None:
        """Each slot's document by its first slot, packed (`loop_stopping.call_units`), else None."""
        return self.units[1]

    def exit_of(self, module, x, step: int | None, *, of, stop: bool, operands=None, left=None):
        """Pass `step`'s exit (from 0; None inside a scan, whose view its coda writes through) from its block
        output `x`, stopped where `stop`: the state a threshold selects of it (the coda's, or under
        `exit_at='block'` the block's own; a call's own stop keeps the coda's its rule read, `selects_block`),
        its normed exit state where a head or the gate reads it (the coda run on `x` in the pass's own cache,
        `_exit_state`), and the normed block output the gate reads under `exit_at='block'` (None
        otherwise). A scan's coda reads the call's inputs and the prelude's publications `operands` hands
        it (`stepped`'s), the call's own where None; a pass's, those inputs and the publications `left` its
        pass left (`left`, the last pass's where None: a counted pass's, `loop_window.counted_passes`)."""
        loop = self.loop
        x = _stopped(x, stop)
        gated = module.exit_states(x) if self.gates_block else None
        leaving = output = None
        if self.exit_outputs or loop.exit_at == "coda":
            inputs, store = (self.inputs, self.prelude) if operands is None else operands[:2]
            # Pass `of`'s exit's coda reads its own routing entries (`_exit_view`).
            inputs = _exit_view(loop, self.model.num_layers, inputs, of)
            leaving = (self.coda(module, x, inputs, store) if step is None else _exit_state(
                module, x, step, train=self.train, decode=self.decode,
                store=self.left if left is None else left, **inputs))
            output = module.exit_states(leaving)
        return (x if self.selects_block else leaving), output, gated

    @property
    def selects_block(self) -> bool:
        """Whether a pass's exit hands on its block output, the coda run once on the chosen states after the
        passes: under a threshold reading a gate on the block's output (`Loop.exit_at='block'`)."""
        return self.gates_block

    def sown(self, module, output, gated, leaving=None, ran=None):
        """Publish the selected exit and, when requested, the detached refinement estimates; whether its pass
        `ran` under a count given per call beside it (`_sown_exits`)."""
        logit = (gate_logit(module, output if gated is None else gated, self.valid, self.heads)
                 if self.loop.exit_gate else None)
        if not module.is_initializing():
            if logit is not None:
                module.sow(EXITS, 'logits', logit)
            if output is not None:
                module.sow(EXITS, 'states', module.head_states(output))
            if ran is not None:
                module.sow(EXITS, 'ran', ran)
        if logit is not None and leaving is not None:
            self.exited.append((leaving, logit))
        return logit

    def ran(self, module, x, passes=None):
        """Every pass of the block over `x`, its input (`injected`): the first (`run_block`, through the
        shared cache's view under `shared_cache`), its state moved under `euler` (`damped`), then every
        later one (under one scan, `counted_step`, where a count `passes` is given, else `fixed`). Its
        state; what each pass exits stays in `exited`, the publications the last left in `left`."""
        loop = self.loop
        x, bank = self.opened(module, x, passes)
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
            x, bank = self.sampled(module, x, bank, passes)
        elif passes is None or self.decode:
            # A cached call's count is one it knows as it traces (`_refuse_count`): its first passes alone.
            x, bank = self.fixed(x, bank, passes)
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
        """Publish the walk's endpoints, each whole and detached: a `FieldPoint`, its offsets, under memory
        lanes a `MemoryBank` of them with its lanes and the total pending beside them (the first pass's, the
        last's, each exit's stacked, the midpoint's), which an objective reads as it is
        (`dew.objectives.refinement.walks`). Counted walks keep at most one intermediate bank."""
        def keep(name, value):
            if value is not None:
                module.sow(REFINEMENT, name, jax.tree.map(jax.lax.stop_gradient, value))

        keep("anchor", self.injected)
        keep("first", self.first_offsets)
        keep("last", bank)
        keep("total_passes", jnp.asarray(self.loop.steps if passes is None else passes, jnp.int32))
        if self.estimates:
            keep("estimates", jax.tree.map(lambda *chunks: jnp.concatenate(chunks), *self.estimates))
        if self.mid is not None:
            # The midpoint's time is where the walk stands with it (`state_times`), from which a shortcut's
            # second half steps (`objectives.refinement._shortcut`): read as the time of the evaluation that
            # made it, both halves of a four-pass spread walk took time 0.
            plan = evaluation_plan(self.loop.sampler, self.loop.steps, self.loop.horizon)
            times = jnp.asarray(state_times(plan), jnp.float32)
            keep("mid", self.mid)
            keep("mid_time", times[self.mid_step])
            keep("mid_step", jnp.asarray(self.mid_step, jnp.int32))

    def remember(self, bank, step):
        if self.estimates is not None:
            self.estimates.append(jax.tree.map(lambda leaf: jax.lax.stop_gradient(leaf)[None], bank))
        if self.mid_step is not None and step == self.mid_step:
            self.mid = jax.lax.stop_gradient(bank)

    def opened(self, module, x, passes=None):
        """The block's first pass over its input `x` (`injected`): the block's own (`run_block`, through the
        shared cache's view under `shared_cache`), its state moved under `euler` (`damped`), or a caller's
        own (`Driven.first`). Its state and bank (a driven loop's carry), the publications it left in
        `left`, its later passes handed theirs at the call's count of passes (`hand_selections`)."""
        loop = self.loop
        self.injected = x
        if self.driven is not None:
            given = self.given(self.inputs, self.prelude)
            carry = self.driven.first(module, x, given)
            self.left = given.get("kv_store")
            self.hand_selections(passes)
            return self.driven.state(carry), carry
        first_pass = self.run_block if self.shared is None else nn.map_variables(
            self.run_block, mapped_collections=WRITTEN, trans_in_fn=self.shared.first,
            trans_out_fn=self.shared.outside, mutable=True)
        reads = residual_reads(loop)
        if reads is not None and module.is_initializing():
            # Every read drawn whatever count of passes a model is first drawn at (`draw_reads`).
            draw_reads(module, reads, x)
        before = _draws(module)
        x, bank, self.left = first_pass(module, module.norm(x + self.injected) if loop.reinject else x,
                                        store=self.prelude, **self.inputs)
        self.hand_selections(passes)
        # Whether the block or its exit coda draws from a stream of the call's (`make_rng`, rows 15800,
        # 17710), each later pass alike. Only when a deterministic block with no model/adapter dropout flag
        # (`not dropped`) has a stochastic exit coda do we pre-split per-pass RNG keys (`self.pass_rngs`),
        # preserving native Linen scan RNG splitting for exact resume on every previously working dropout /
        # LoRA-dropout route.
        dropped = module.drops_masks or adapter_dropout()
        self.draws = _draws(module) > before
        coda_draws = (not self.draws and self.exiting and self.span[1] < module.num_layers
                      and not module.is_initializing()
                      and bool(drawn_streams(
                          module, lambda lifted: self.exit_of(lifted, x, None, of=0, stop=True))))
        if coda_draws:
            self.draws = True
        if (coda_draws and not dropped and loop.steps > 1 and not module.is_initializing()
                and module.scope is not None):
            streams = sorted(name for name in module.scope.rngs if name != "params")
            if streams:
                self.pass_rngs = {name: split_rng(module, name, (loop.steps - 1, 2)) for name in streams}
        if loop.euler and loop.steps > 1:
            # An Euler loop's first pass moves its state as every later one does (`Loop.euler`).
            x = damped(self.injected, x, loop.steps)
        self.first_offsets = bank if reads is not None else None
        return x, bank

    def hand_selections(self, passes=None) -> None:
        """Have every later pass enter with what the first left for them (`left`) beside the prelude's
        publications: the selections the passes share (`Loop.share_selection`, `MixerContext.pass_selection`)
        and the attention layers' keys and values (`Loop.pass_kv_window`, `PASS_KV`), across a backprop cut as
        the first pass's state (`Loop.backprop_steps`, at the call's count `passes`)."""
        loop = self.loop
        if self.left is None:
            return
        names = [*(map(pass_selection, range(*self.span)) if loop.share_selection else ()),
                 *((PASS_KV,) if loop.pass_kv_window is not None else ())]
        handed = {name: self.left[name] for name in names if name in self.left}
        count = loop.steps if passes is None else passes
        stop = loop.backprop_steps is not None and count > loop.backprop_steps
        self.prelude = {**(self.prelude or {}), **_stopped(handed, stop)}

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
        # The times as the call gives them, a scalar's, a row's `[B]` or a token's `[B, *tokens]`, each laid
        # over its leaf's token axes alone: a stream's `[.., M, D]` and a write's `[.., H, d]` alike.
        times = jnp.asarray(self.refining, jnp.float32)
        point = jax.tree.map(lambda first, end: refined_point(first, end, times), self.first_offsets, last)
        # The reads' weights at the times as `refined` forms them: one scalar's `[knots]`, a row's
        # `[B, 1, knots]`, a token's `[B, S, knots]`.
        weights = reads.row_weights(tau=jnp.asarray(self.refining, jnp.float32))
        weights = weights[:, None] if weights.ndim == 2 else weights
        unwritten = nn.map_variables(self.run_block, mapped_collections=True, init=False, mutable=False)
        _, estimate, _ = unwritten(module, anchor, (point, weights), **self.inputs)
        return bank_point(estimate)

    def sampled(self, module, x, first, count: int | None = None):
        """A residual-read loop's later evaluations by its sampler (`Loop.sampler`, `evaluation_plan`), the
        plan's first `count - 1` at their own times where a call gives its passes' `count` (a draft's), its
        exit the pass before's where every pass exits: each evaluation's point formed from the walk
        (`walked_point`: the latest estimate, the chord toward it from the first pass's offsets `first`, an
        integration's state or a Heun step's trial point) and its weights at its time, and what it leaves
        moving the walk (`walked_moved`). An inference's evaluations run as `fixed` runs its passes
        (`form`): under one scan of their collections, a row of the plan a step (`scanned`), the last apart
        where the coda reads its publications or a shared cache's; a training step's, and any other, each
        traced alone over its own (`own_view`), drawing every stream it reads (its dropout's, its stochastic
        rounding's) as each pass alone does; a traced `count`'s each switched on it (`counted_passes`). The
        state the coda reads (`integrated`)."""
        loop = self.loop
        reads = residual_reads(loop)
        traced = count is not None and not isinstance(count, int)
        plan = evaluation_plan(loop.sampler, loop.steps, loop.horizon)
        plan = plan if count is None or traced else plan[:count - 1]
        if not plan:
            # One evaluation, its first pass: no offsets formed where none are read or sown.
            return x, first
        assert reads is not None and first is not None
        if _integrates(plan) and _coda_reads_block(module, self.span):
            # Its coda reads the state its integration ends at, which no evaluation's layers published.
            raise ValueError(f"under the {loop.sampler!r} sampler the coda reads the integration's endpoint, "
                             "which no evaluation of the block published: a coda reading what the block's "
                             "layers publish runs under the fixed or rising sampler")
        rows = plan_steps(plan, bank_point(first).dtype)
        if traced:
            return counted_passes(self, x, (first, bank_point(first)), count, walk=(first, plan, rows, reads))
        scanned = range(1, len(plan) + 1 - self.last_apart)
        latest, slope = first, bank_point(first)
        if not self.train and self.form(scanned) == "scanned":
            for steps, exits in self.exit_runs(scanned):
                x, (latest, slope) = self.scanned(x, None, steps, exit_stop=False, enter_stop=False,
                                                  walk=(first, rows, latest, slope), exits=exits)
        else:
            scanned = range(1, 1)
        if len(scanned) == len(plan):
            return self.integrated(module, x, latest, plan)
        # A decode's evaluations each a call of one program over its own collections (`form`'s `once`).
        once, programs = not self.train and self.form(range(1, len(plan) + 1)) == "once", {}

        def evaluate(index, evaluation, point):
            nonlocal x
            weights, step = reads.row_weights(index=index, tau=evaluation.tau), index + 1
            if once and step <= len(plan) - self.last_apart:
                exits = self.exits_before(step)
                program = self.once_program(programs, exits)
                (x, offsets), (leaving, output, gated) = self.once_pass(program, (x, point), step, weights)
                if output is not None or gated is not None:
                    self.sown(self.model, output, gated, leaving)
                if self.loop.walk.latest:
                    self.remember(offsets, step)
                return offsets
            x, offsets = self.unrolled(x, point, step, self.own_view(step), exit_stop=False, enter_stop=False,
                                       theta=weights)
            return offsets
        # The walk finished before its state is read: each evaluation moves it (`evaluate`).
        latest = walk(plan, first, evaluate, start=len(scanned), walked=(latest, slope), rows=rows,
                      observe=self.remember if self.mid is not None else None)
        return self.integrated(module, x, latest, plan)

    def integrated(self, module, x, latest, plan):
        """The state the coda reads after a walk of `plan`'s later evaluations ending at `latest`
        (`sampled`): an estimating sampler's last evaluation's own `x`; an integration's, the block's input
        plus its endpoint's offsets (one Euler step's, its one evaluation's own, never rebuilt from its
        offsets)."""
        if _integrates(plan):
            wide = at_least_fp32(x.dtype)
            assert self.injected is not None
            endpoint = self.injected.astype(wide) + jnp.sum(bank_point(latest), axis=0)
            x = endpoint.astype(_stream_dtype(module, self.injected))
        return x, latest

    def pass_block(self, module, x, bank=None, *, store=None,
                   span_exchange: Literal["capture"] | SpannedRecord | None = None, **inputs):
        """One pass of the block (`_passed`) over `x` and `bank`, reading `store`'s publications."""
        # The whole stack's block reads no span; every other its own.
        block = None if self.loop.layers is None and self.loop.blocks is None else self.span
        return _passed(module, x, bank, block=block, train=self.train, decode=self.decode, store=store,
                       span_exchange=span_exchange, **inputs)

    def coda(self, module, x, inputs: dict, store):
        """Run the layers after the repeated block over this pass's output and publications."""
        _, end = self.span
        layers = self.model.num_layers
        if end == layers:
            return x
        return _part(module, x, span=(end, layers), train=self.train, decode=self.decode,
                     kv_store=None if store is None else dict(store), **inputs)

    def pass_inputs(self, inputs: dict, step) -> dict:
        """The call's `inputs` as later pass `step` (static or traced) reads them: a routing replay's record
        holding each pass's block apart (`routed_layers`), the block reads this pass's own entries."""
        layered = inputs.get("per_layer_input")
        if layered is None or layered.experts is None:
            return inputs
        first, end = self.span
        offset = pass_offset(self.loop, self.model.num_layers, step, self.block)
        return {**inputs, "per_layer_input": layered.passed(first, end - first, offset)}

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

    def fixed(self, x, bank, count: int | None = None):
        """Run later passes with a static gradient cut. Split at the cut and isolate the last pass
        when it owns the shared cache or publishes values to the coda. A cached call's `count` (a
        speculative draft's) runs the first passes alone, every other pass's cache as it stands; a traced one
        each pass it may reach under a switch on it (`loop_window.counted_passes`)."""
        if self.stops and (not self.decode or x.shape[1] == 1):
            # A cached call of several tokens runs every pass (`Loop`'s doc); a capture of any method keeps
            # what no switch returns (a method's non-array return), each pass unrolled, where no cache keeps
            # each row's exiting pass's writes (`kept_rows`).
            if not captures_any_method(self.model):
                return self.stopping(x, bank)
            if self.decode:
                raise ValueError("a cached call keeps each row's exiting pass's cache by switches, which "
                                 "return no method's non-array: capture the modules' calls "
                                 "(capture_intermediates=True)")
        if count is not None and not isinstance(count, int):
            return counted_passes(self, x, bank, count)
        loop, last_apart = self.loop, self.last_apart
        total = loop.steps if count is None else count
        cut = None if loop.backprop_steps is None else loop.steps - loop.backprop_steps
        scanned = range(1, total - last_apart)
        # A cut stops gradients alone: an initialization, which takes none, runs its passes whole, a scan's
        # one trace where its form scans them.
        segments = ((scanned,) if cut is None or cut not in scanned or self.model.is_initializing() else
                    (range(scanned.start, cut), range(cut, cut + 1), range(cut + 1, scanned.stop)))
        if len(scanned) > 1 and self.form(scanned) == "once":
            # Every pass a call of one program, the cut a stop each call states (`once`): split at the cut,
            # its passes alone each traced the block again.
            x, bank = self.once(x, bank, scanned, cut=cut)
        else:
            for steps, exits in (run for segment in segments for run in self.exit_runs(segment)):
                # A pass at or before the cut exits without passing its own gradient back.
                exit_stop, enter_stop = cut is not None and steps.stop - 1 <= cut, steps.start == cut
                if self.form(steps) == "unrolled":
                    for step in steps:
                        x, bank = self.unrolled(x, bank, step, self.own_view(step), exit_stop=exit_stop,
                                                enter_stop=step == cut)
                else:
                    x, bank = self.scanned(x, bank, steps, exit_stop=exit_stop, enter_stop=enter_stop,
                                           exits=exits)
        if last_apart and total > 1:
            # The last pass apart, cut as its segment of the scan would be.
            last = total - 1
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
        # every pass (`QuantizedTrace.rounds_stochastically`). Where it drops no masks, keep the original
        # per-pass draws: a scan would split a key over the passes instead.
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
        if (self.decode and self.shared is None
                and not ((self.train and dropped) or self.draws or model.is_initializing())):
            # Each pass's cache where it lies, no scan stacking it (row 17288); a call drawing a stream (a
            # training call's masks; a decode under no training draws none, whatever its rates) or its
            # parameters keeps the scan, one program's call drawing from none (`once`, as below).
            return "once"
        # Any other step whose block draws from a stream of the call's (`draws`, its first pass's: a memory
        # mixer's network's dropout, row 15800) keeps the scan too: one program's call draws from no stream
        # (`once`), which stacks no pass's residuals (the module's account), the block traced once for them.
        if (self.train and not dropped and not self.draws
                and (residual_reads(loop) is None or not grouped_pass(model, self.train, self.decode))):
            return "once"
        return "scanned"

    def stopping(self, x, bank):
        """Use the stopping rule to finish a row, retaining its state and cache at that exit."""
        model, loop, halt = self.model, self.loop, self.halt
        assert halt is not None, "a loop stops by a stop (`stops`)"
        _, end = self.span
        real = every_token(x) if self.valid is None else self.valid.astype(bool)
        stopping = Stopping(halt, loop.steps, real, *self.units[1:], axes=group_axes(x),
                            whole_rows=reads_rows(model, self.span))
        # A cached call's block cache as each row's exiting pass left it, chosen as its rows exit
        # (`kept_rows`).
        chosen = self.block_cache(model) if self.decode else None
        normed_output = end == model.num_layers and model.normed_output

        def run(module, state, *, step, rows, normed, theta=None):
            carry, left = state
            # Under a cache, each row that exited at a pass before writes none of this one's entries.
            with holding(None if chosen is None else stopping.exited[:, 0]):
                return self.stopped_pass(module, carry, left, step=step,
                                         normed=normed if normed_output else None, rows=rows, theta=theta)

        def exiting(module, state, *, step):
            (x, _), _ = state
            # A scan's traced step runs its coda through the scan's view of its pass (`stop_scanned`).
            selected, output, gated = self.exit_of(module, x, step if isinstance(step, int) else None,
                                                   of=step, stop=False)
            assert selected is not None, "a stop selects a state: the coda's, or the block's own"
            states = None if output is None else module.head_states(output)
            return selected, PassExit(states, self.sown(module, output, gated)), output

        def compacting(state):
            _, left = state
            return self.compacts and compactable(model, (self.inputs, self.prelude, left), *x.shape[:2])

        def ran(state):
            # The publications the pass left, which its exit's coda reads (`exit_of`), and under a cache the
            # block's entries each row's exiting pass leaves (its rows' own; no store's entry of a row the
            # pass held, `kv_retention.kept_rows`): one cache beside the working one, never one a pass (row
            # 13059).
            nonlocal chosen
            _, self.left = state
            if chosen is not None:
                chosen = kept_rows(chosen, self.block_cache(model), stopping.exited[:, 0])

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

    def own_view(self, step: int):
        first, end = self.span
        offset = pass_offset(self.loop, self.model.num_layers, step, self.block)
        return self.shared or PassView(offset, first, end - first,
                                       firsts=step >= 1 and self.loop.pass_kv_window is not None)

    def pass_rng(self, step, part: int) -> dict[str, jax.Array] | None:
        """Per-logical-pass RNG keys (`part=0` exit coda, `part=1` repeated block; row 17710)."""
        if self.pass_rngs is None or step is None:
            return None
        index = step - 1 if isinstance(step, int) else jnp.maximum(step - 1, 0)
        return {name: keys[index, part] for name, keys in self.pass_rngs.items()}

    def unrolled(self, x, bank, step: int, view, *, exit_stop: bool, enter_stop: bool, theta=None):
        """A later pass traced alone over `view`'s collections, the one before it exiting first if all do;
        `theta`, its own where its walk gives it (`sampled`), else its step's (`_theta`)."""
        model = self.model
        _, end = self.span
        normed = None
        if self.exits_before(step):
            exit_rng = self.pass_rng(step, 0)
            selected, output, gated = (
                self.exit_of(model, x, step - 1, of=step - 1, stop=exit_stop) if exit_rng is None
                else with_rngs(model, exit_rng,
                               lambda m: self.exit_of(m, x, step - 1, of=step - 1, stop=exit_stop)))
            self.sown(model, output, gated, selected)
            normed = output if end == model.num_layers and model.normed_output else None
        (x, bank), _, self.left = self.stepped(model, (x, bank), theta, step=step, view=view, normed=normed,
                                               enter_stop=enter_stop, exits=False)
        if self.loop.walk.latest:
            self.remember(bank, step)
        return x, bank

    def stepped(self, module, carry, theta=None, *, step, view=None, normed=None, exit_stop=False,
                enter_stop=False, operands=None, block=None, exits=True,
                span_exchange: Literal["capture"] | SpannedRecord | None = None):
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
        inputs = self.pass_inputs(inputs, step)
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
            exit_rng = self.pass_rng(step, 0)
            selected, output, gated = (
                self.exit_of(module, x, None, of=step - 1, stop=exit_stop, operands=operands)
                if exit_rng is None
                else with_rngs(module, exit_rng,
                               lambda m: self.exit_of(m, x, None, of=step - 1, stop=exit_stop,
                                                      operands=operands)))
            normed = output if self.span[1] == module.num_layers and module.normed_output else None
            exited = (selected if self.exit_states else None, output if self.exit_outputs else None, gated)
        entered, bank = _entered(module, x, bank, injected, stop=enter_stop, normed=normed, theta=theta)
        run = block or self.run_block
        if view is not None:
            run = nn.map_variables(run, mapped_collections=WRITTEN, trans_in_fn=view.inside,
                                   trans_out_fn=view.outside, mutable=True)
        messages = self.loop.messages
        clock = None if messages is None else messages.clock(step)
        block_rng = self.pass_rng(step, 1)
        extra_block = {} if span_exchange is None else {"span_exchange": span_exchange}
        routing = self.loop.router_weights(step)
        if routing is not None and not self.train:
            routing = one_row(routing, self.loop.router_row(step))
        with passed_with(routing), clocked(clock):
            out, bank, left = (
                run(module, entered, bank, store=store, **extra_block, **inputs) if block_rng is None
                else with_rngs(module, block_rng,
                               lambda m: run(m, entered, bank, store=store, **extra_block, **inputs)))
        return (_stepped(self.loop, out, entered, injected), bank), exited, left

    def pass_stack(self, steps: range, *, stacked: bool, exits_after: bool = False,
                   ran: jax.Array | None = None) -> tuple[PassStack, tuple[str, ...]]:
        """What the passes `steps` write, as `PassStack` maps it, and the collections it maps: stacked for a
        scan of them (`scanned`), or unstacked, one pass's alone, for a call of the passes' program
        (`once`). Each pass's collections are its view's (`PassView`), under its coda's where the pass before
        it exits (`ExitingPass`, `exits_before`), or with `exits_after`, a stop's, the coda's its own exit
        runs after it; `ran`, whether each ran under a count given per call (`PassStack.ran`)."""
        model, loop = self.model, self.loop
        layers = model.num_layers
        first, end = self.span
        views = [PassView(pass_offset(loop, layers, step, self.block), first, end - first,
                          firsts=step >= 1 and loop.pass_kv_window is not None) for step in steps]
        if exits_after:
            # A stop's pass, its exit read after it, the coda under that exit's own entries (`_exit_state`).
            if end < layers:
                views = [ExitingPass(view, PassView(exit_offset(loop, layers, step), end, layers - end))
                         for view, step in zip(views, steps, strict=True)]
        elif self.exiting:
            views = [ExitingPass(view, PassView(exit_offset(loop, layers, step - 1), end, layers - end))
                     if self.exits_before(step) else view for view, step in zip(views, steps, strict=True)]
        # The collections a pass sows into beside those a stack writes, which an unrolled pass appended
        # to: those the first pass made, and captured intermediates and a watch's reports, which a module
        # only the later passes call first makes inside the scan (the final norm `_preamble` reads by, a
        # residual read's site, row 17096).
        appended = frozenset(collection for collection in (*model.variables, 'intermediates', INSPECTED)
                             if model.is_mutable_collection(collection)) - {*WRITTEN, 'params', 'constants'}
        stack = PassStack(views, shared=self.shared is not None, appended=appended, stacked=stacked, ran=ran)
        return stack, (*WRITTEN, *sorted(appended))

    def once(self, x, bank, steps: range, *, cut: int | None):
        """Trace one later pass and reuse it without stacking the backward residuals: one program a form of
        the pass (`once_program`: whether the pass before exits, `exits_before`, and the cut's stops, static,
        `fixed`'s: a pass at or before the cut exits without passing its gradient back, the pass at it enters
        stopped), so a reverse pass prunes every pass before the cut, its residuals and its backward, as it
        prunes an unrolled one's (row 2696). Each call appends its own router and diagnostic output in pass
        order."""
        model, loop = self.model, self.loop
        rows = _theta(model, loop, steps, rows=True)
        programs: dict[tuple[bool, bool, bool], Callable] = {}
        passed = []
        for index, step in enumerate(steps):
            program = self.once_program(programs, self.exits_before(step),
                                        exit_stop=cut is not None and step <= cut, enter_stop=step == cut)
            theta = (_theta(model, loop, steps) if rows is None
                     else jax.tree.map(lambda row, index=index: row[index], rows))
            (x, bank), exited = self.once_pass(program, (x, bank), step, theta)
            passed.append(exited)
            self.remember(bank, step)
        # Each pass's exit sown in pass order as an unrolled pass sows its own (`sown`), its gate reading
        # that pass's states alone: a stack of every pass's, as a scan's outputs are, sets a pass axis
        # before a batch split over a mesh, whose rows the gate's projection cannot merge with it.
        for leaving, output, gated in passed:
            if output is not None or gated is not None:  # an exit a head, gate or threshold reads
                self.sown(model, output, gated, leaving)
        return x, bank

    def once_program(self, programs: dict[tuple[bool, bool, bool], Callable], exits: bool, *,
                     exit_stop: bool = False, enter_stop: bool = False) -> Callable:
        """The later passes' program whose pass before exits or not (`exits`, `exits_before`), its exit and
        its entry stopped where `exit_stop` and `enter_stop` say (an exit's stop none reads where no pass
        exits), traced once for every pass of that form a walk calls it on (`traced_once`, in `programs`)."""
        form = (exits, exits and exit_stop, enter_stop)
        if form not in programs:
            programs[form] = traced_once(self.stepped, exit_stop=form[1], enter_stop=enter_stop, exits=exits)
        return programs[form]

    def once_pass(self, program, carry, step: int, theta):
        """Later pass `step` from `carry`: `program` (`traced_once`'s) over its own collections alone."""
        view, mapped = self.pass_stack(range(step, step + 1), stacked=False)
        run = nn.map_variables(program, mapped_collections=mapped, trans_in_fn=view.inside,
                               trans_out_fn=view.outside, mutable=True)
        return run(self.model, carry, theta, (self.inputs, self.prelude, self.injected),
                   jnp.asarray(step, jnp.int32))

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
        ran = None if passes is None or walk is not None else xs[1] < passes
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
            (state, self.mid), (exited, estimates) = self.scan(keeping, steps, (carry, self.mid), xs, ran=ran)
            if self.estimates is not None:
                self.estimates.append(estimates)
        else:
            state, exited = self.scan(later, steps, carry, xs, ran=ran)
        return self.left_exits(state, exited, steps, passes, exits)

    def left_exits(self, state, exited, steps: range, passes, exits: bool):
        """The state and bank a scan of the later passes `steps` left (`scanned`, `loop_window.cut_window`),
        their exits sown where `exits` reads them (`_sown_exits`), each beside whether it ran under a count
        `passes` given per call."""
        (x, bank), (leavings, outputs, gated) = scan_left(state, exited)
        if exits and (self.exit_outputs or gated is not None):
            ran = None if passes is None else jnp.arange(steps.start, steps.stop) < passes
            self.exited.extend(_sown_exits(self.model, leavings, outputs, gated, ran, self.valid, self.heads))
        return x, bank

    def scan(self, later, steps: range, carry, xs, *, exits_after: bool = False, kept=None, ran=None,
             differentiated: bool = True):
        """`later(module, carry, x)` over the later passes `steps` under one scan of their collections
        (`pass_stack`, stacked; the coda each exit runs after it with `exits_after`), each pass's `x` its row
        of `xs`, a shared cache carried from pass to pass: the scan every scanning driver runs (`scanned`,
        `stop_scanned`). The carry the last pass left, and the passes' outputs stacked; with `kept(view,
        variables)`, what they write is its to keep (`loop_window._scanned`), not appended (`PassStack`,
        each pass's where it `ran`, under a count given per call). When `differentiated` holds in training
        under a host-offloading rung (`offloads`), the outer pass scan is unrolled before AD
        (`_rebind_top_scan`) so each pass's inner span/layer scan or `recomputed_pass` endpoint allocates
        its own host buffer directly rather than routing host buffers through an outer while loop."""
        view, mapped = self.pass_stack(steps, stacked=True, exits_after=exits_after, ran=ran)
        shared = self.shared is not None
        stacked = tuple(collection for collection in mapped if not shared or collection != 'cache')
        broadcast = DenyList(mapped)
        scope = self.model.scope
        check_constancy = (
            self.model.is_initializing()
            or (scope is not None and not is_filter_empty(intersect_filters(scope.mutable, broadcast))))
        # Flax shares a child's counters with later calls at the same path. An exit
        # must see every stream the final coda can split, including rounding. Keys
        # already assigned by logical pass (`pass_rng`) need no second split.
        split_rngs: dict[PRNGSequenceFilter, bool] = {
            "params": False, DenyList("params"): self.pass_rngs is None}
        scan = nn.scan(later, variable_axes={stacked: 0}, variable_carry='cache' if shared else False,
                       variable_broadcast=broadcast, split_rngs=split_rngs,
                       length=len(steps), metadata_params={nn.PARTITION_NAME: None},
                       check_constancy_invariants=check_constancy)
        if differentiated and self.train and not self.model.is_initializing() and offloads(self.model):
            scan = staged_scan(scan, _rebind_top_scan)
        return nn.map_variables(scan, mapped_collections=mapped, trans_in_fn=view.inside,
                                trans_out_fn=view.outside if kept is None else functools.partial(kept, view),
                                mutable=True)(self.model, carry, xs)

    def counted_step(self, module, carry, theta, step, passes, first: int = 1, *, exits: bool = True):
        """Run this pass below the count, its exit in row `step - first` of the carried exits, its parameters
        read through their carried taps (`gradient_taps`); the switch cuts gradients before the backprop."""
        # The pass checkpointed, not its switch (`spanned.recomputed_pass`), stopped at the cut (`fixed`).
        backprop = self.loop.backprop_steps
        at_cut = False if backprop is None else step == passes - backprop

        def ran(module, carry, held: bool = False):
            # A held pass, before the cut, passes no gradient back through its block; its exit, read from the
            # state stopped where it enters the coda, still trains the coda, norm and gate (`fixed`).
            state, exited, _ = taps_read(self.stepped, carry[3])(
                module, carry[:2], theta, step=step, exit_stop=held or at_cut,
                enter_stop=not held and at_cut, block=self.pass_block, exits=exits)
            state = jax.lax.stop_gradient(state) if held else state
            return (*state, exits_filled(carry[2], exited, step - first), taps_relayed(carry[3]))

        # A skipped pass hands its carry on: its exits' row as `exit_buffers` wrote it, its taps as is.
        skip, held = (lambda module, carry: carry), (lambda module, carry: ran(module, carry, held=True))
        run, held = (recomputed_pass(each, self.model) if self.loop.checkpoints else each
                     for each in (ran, held))
        branches = (skip, run) if backprop is None else (skip, held, run)
        return taps_stopped(lambda module, carry: sown_switch(
            counted_branch(step, passes, backprop), branches, module, carry), carry[3])(module, carry)


def _rebind_top_scan(equation, operands):
    """Unroll only the top-level pass `scan_p` into a static loop of its body, leaving nested scans
    (a span's sub-blocks, a layer stack's repeats) rolled so each pass's offloaded residuals allocate
    directly in host memory without an outer while loop or host concatenation."""
    if equation.primitive is not jax.lax.scan_p or equation.params["length"] == 0:
        return bound(equation, operands)
    body = scan_body(equation)
    n_consts, n_carry = scan_counts(equation)
    length = equation.params["length"]
    reverse = equation.params["reverse"]
    consts = operands[:n_consts]
    carry = list(operands[n_consts:n_consts + n_carry])
    xs = operands[n_consts + n_carry:]
    ys_rows: list[list] = []
    order = range(length - 1, -1, -1) if reverse else range(length)
    held = jax.sharding.get_abstract_mesh()
    mesh = held if held.manual_axes and held != equation_mesh(equation.ctx) else None
    context = equation.ctx if mesh is None else meshed_context(equation.ctx, mesh)
    with context.manager:
        for iteration in order:
            x_i = [x[iteration] for x in xs]
            step_out = interpreted(body.jaxpr, body.consts, [*consts, *carry, *x_i], bound)
            carry = step_out[:n_carry]
            ys_rows.append(step_out[n_carry:])
        if reverse:
            ys_rows.reverse()
        n_ys = len(body.jaxpr.outvars) - n_carry
        ys = [jnp.stack([row[output] for row in ys_rows], axis=0) for output in range(n_ys)]
    return [*carry, *ys]


def _drafted_passes(model) -> int:
    """The fewest passes recording every visit a looped `model`'s block drafter reads (`VisitDrafting`), one
    for a model whose drafter reads none."""
    return model.drafted_passes if isinstance(model, VisitDrafting) else 1


def _draws(module: nn.Module) -> int:
    """How many keys `module` and every module below it have drawn from the call's streams but `params` so
    far (`make_rng`): Flax counts each scope's draws by stream in a tree beside its children's, which a lifted
    transform shares with the scopes it lifts (`flax.core.lift.pack`), so a pass that draws adds to it."""
    def counted(counters) -> int:
        return sum(counted(held) if isinstance(held, dict) else 0 if stream == 'params' else held
                   for stream, held in counters.items())
    return 0 if module.scope is None else counted(module.scope.rng_counters)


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


def _sown_exits(model, leavings, outputs, gated, ran, valid, heads) -> list[tuple[jax.Array, jax.Array]]:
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
    logits = ([gate_logit(model, read[index], valid, heads) for index in range(read.shape[0])]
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


def _exited(exited, last, threshold: float) -> tuple[jax.Array, jax.Array]:
    """Each token's exiting pass's state (`exit_choice`), from the earlier passes' `(state, gate logit)`
    and the last pass's state, which a token none of them exits takes, and that pass, 1-based `[B, L]`."""
    choice = exit_choice([logit for _, logit in exited], threshold)
    leaving = jnp.stack([state for state, _ in exited] + [last])
    return (jnp.take_along_axis(leaving, choice[None, ..., None], axis=0)[0], choice.astype(jnp.int32) + 1)
