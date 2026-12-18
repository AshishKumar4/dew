"""A count of passes given per call whose gradient a cut truncates (`Loop.backprop_steps`), run as two scans:
the passes before the cut under one that differentiates nothing, every value it reads stopped, and the last
`backprop_steps` passes under one of that many steps, from wherever the count puts the cut (row 16817). A
backward pass transposes no conditional but a gathered window's skip of a step before the first later pass
(`window_passes`), and saves residuals for the window's passes alone, where one scan over every pass the loop
allows switched each between skipped, held and run, and saved the run branch's residuals for every pass, a
skipped one's written as zeros.

What a held pass sows (its routers' loads, its attention's maxima) is kept as a constant: a router's balance
loss differentiates through the window's passes alone. Its exit, read from its stopped state, still trains
the coda, the norm and the gate: the held passes' entering states are kept, and their exits run after the
held scan under one scan of their own, outside it. Each scan's sows are stitched into one row a later pass,
in pass order, as one scan of every pass sows them (`_published`).

A cached call's traced count, and a sampled walk's, runs each later pass it may reach under a switch on it
(`counted_passes`), a row's own count holding its tokens out of the passes past it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from dew import _cache
from dew.batch import sows_appended
from dew.layout import coordinates as build_coordinates

from ..dropout import adapter_dropout
from ..inputs import AttentionMetadata
from ..kv_cache import AdmittedRows, holding
from ..kv_retention import kept_rows
from ..pass_rules import (
    exit_buffers,
    exits_filled,
    gradient_taps,
    taps_read,
    taps_relayed,
    taps_stopped,
    walked_moved,
    walked_point,
)
from ..protocols import fixed_remat
from ..sharding import explicit_placement
from .loop_stopping import sown_switch
from .spanned import recomputed_pass


def counted_branch(step, passes, backprop_steps: int | None) -> jax.Array:
    """The branch later pass `step` of a count `passes` given per call takes (`looping._Passes.counted_step`,
    and tier 3's, `torchax_fallback._Seam.replayed`): 0, skipped, at or past `passes`; without
    `backprop_steps`, 1, run; with it, 1, run passing no gradient back, before the last `backprop_steps`
    passes the count allows, else 2, run."""
    if backprop_steps is None:
        return (step < passes).astype(jnp.int32)
    return jnp.where(step >= passes, 0, jnp.where(step < passes - backprop_steps, 1, 2)).astype(jnp.int32)


def counted_passes(looped, x, bank, passes, walk=None):
    """Every later pass of `looped` (`looping._Passes`) a traced count `passes` may reach, one for every row
    or a row's own `[B]` (`DecoderState.passes`; a cache row's under a serving step's mixed call, each token
    at its row's: `_token_counts`), each traced alone over its own collections and run where a count reaches
    it, skipped past every count (`sown_switch`): the exit of the pass before it first where every pass
    exits (`exits_before`, as `_Passes.unrolled` runs it, from the state and publications the pass before
    left, sown after the switch beside whether each token's count reached it), then the pass, entering a
    cache its passes share as the first pass found it (`SharedPassView`, an operand of the switch); a token
    past its count taking no part in either. The state, bank and publications of the last pass each count
    reaches, every entry of a pass it does not as it stands, and of a shared cache each row's last pass's
    (`kv_retention.kept_rows`, the later passes writing no entry of a row past its count, `kv_cache.holding`):
    one program for every count.

    A sampled loop's walk (`walk`, `(first, plan, rows, reads)` of `_Passes.sampled`, `bank` its `(latest,
    slope)`) runs the whole plan so, each evaluation at its own time reading its point of the walk and
    moving it (`walked_point`, `walked_moved`), the walk carried through the switch; its coda reads an
    integration's endpoint where a count's prefix of the plan integrates (`_Passes.integrated`), else the
    last evaluation's own state."""
    model, shared = looped.model, looped.shared
    own = jnp.ndim(passes) > 0
    counts = _token_counts(looped.inputs, passes, x.shape[1]) if own else passes
    bound = _counted_bound(looped.inputs, counts) if own else passes
    kept = looped.block_cache(model) if shared is not None and own and looped.decode else None
    retains = kept is not None
    entering = None if shared is None else shared.entering

    def skip(module, carry):
        return carry, None
    carry = ((x, bank, looped.left), entering)
    for step in range(1, looped.loop.steps):
        reached = step < counts if own else None
        # Under a cache its passes share, each row past its count writes none of this pass's entries.
        past = passes <= step if retains else None

        def run(module, carry, step=step, reached=reached, past=past):
            (held, entering), exited, normed = carry, None, None
            x, bank, left = held
            inputs = looped.inputs if reached is None else _tokens_held(looped.inputs, reached, x.shape[:2])
            given = (inputs, looped.prelude, looped.injected)
            if looped.exits_before(step):
                _, output, gated = looped.exit_of(module, x, step - 1, stop=False, operands=given, left=left)
                exited = (output, gated)
                normed = output if looped.span[1] == module.num_layers and module.normed_output else None
            point, theta = bank, None
            if walk is not None:
                (first, plan, _, reads), (latest, slope) = walk, bank
                point = walked_point(_walk_row(walk, step), first, latest, slope)
                theta = reads.row_weights(index=step - 1, tau=plan[step - 1].tau)
            view = (looped.own_view(step) if entering is None
                    else dataclasses.replace(shared, entering=entering))
            with holding(past):
                (x, offsets), _, left = looped.stepped(module, (x, point), theta, step=step, view=view,
                                                       normed=normed, operands=given, exits=False)
            moved = (offsets if walk is None
                     else walked_moved(_walk_row(walk, step), walk[0], bank[0], bank[1], offsets))
            if reached is not None:
                (x, left), moved = (_rows_kept(reached, (x, left), (held[0], held[2])),
                                    _rows_kept(reached, moved, held[1], axis=0 if walk is None else 1))
            return ((x, moved, left), entering), exited

        carry, exited = sown_switch(counted_branch(step, bound, None), (skip, run), model, carry)
        if exited is not None:
            looped.sown(model, *exited, ran=step < counts)
        if kept is not None:
            kept = kept_rows(kept, looped.block_cache(model), passes <= step)
        if walk is not None and looped.mid is not None:
            # A shortcut query's midpoint, the walk where it stands at its step (`_Passes.remember`).
            take = step == looped.mid_step
            looped.mid = jax.tree.map(lambda new, old, take=take: jnp.where(take, new, old),
                                      jax.lax.stop_gradient(carry[0][1][0]), looped.mid)
    (x, bank, looped.left), _ = carry
    for name, entries in (kept or {}).items():
        model.put_variable('cache', name, entries)
    if walk is None:
        return x, bank
    latest, _ = bank
    moved, _ = looped.integrated(model, x, latest, walk[1])
    return _rows_kept(_integrating(walk[1], counts), moved, x), latest


def _token_counts(inputs: Mapping, passes: jax.Array, tokens: int) -> jax.Array:
    """Each of a cached call's `tokens`' count of passes from a count given per row (`counted_passes`): a
    call row's own `[B]`; under a serving step's mixed call (`dew.nn.inputs.Admitted`: its one row of every
    cache row's token, then the admitted pieces), a cache row's `[rows]`, each token at its row's `[1,
    tokens]`, a piece's at its slot's (`dew.nn.kv_cache.AdmittedRows`; a padding piece's, the last row's)."""
    metadata = inputs.get("attention_metadata")
    admitted = None if metadata is None else metadata.admitted
    if admitted is None:
        return passes
    layout = AdmittedRows.of(admitted, passes.shape[0], tokens)
    pieces = passes[jnp.minimum(admitted.slots, passes.shape[0] - 1)]
    return layout.joined(passes[:, None], jnp.broadcast_to(pieces[:, None], (layout.pieces, layout.width)))


def _counted_bound(inputs: Mapping, counts: jax.Array) -> jax.Array:
    """The most passes a real token's count reaches (`counted_passes`' bound: a pass past it skipped for every
    row): each real token's count (`_token_counts`: a row's `[B]`, each token at its row's, or a mixed call's
    `[1, T]`), a token the call holds out (`AttentionMetadata.valid`: a finished slot's, a padding piece's)
    counting none, whatever count its slot last held (row 17544: a finished slot's count of four ran every
    later request's step through four passes)."""
    metadata = inputs.get("attention_metadata")
    valid = None if metadata is None else metadata.valid
    if valid is None:
        return jnp.max(counts)
    return jnp.max(jnp.where(valid, counts[:, None] if counts.ndim == 1 else counts, 0))


def _walk_row(walk, step: int):
    """Evaluation `step`'s row of a walk's plan (`counted_passes`'s `walk`, its `Steps`)."""
    return jax.tree.map(lambda column: column[step - 1], walk[2])


def _integrating(plan, counts) -> jax.Array:
    """Whether a walk of each count's prefix of `plan` (`counts`, its first pass among them) moves an
    integration's state, the coda reading its endpoint (`looping._integrates`): a count past an evaluation
    that moves no estimate."""
    moved = np.cumsum([evaluation.moves != "estimate" for evaluation in plan]) > 0
    return jnp.asarray(np.concatenate([[False], moved]))[jnp.clip(counts, 1, len(plan) + 1) - 1]


def _tokens_held(inputs: Mapping, reached: jax.Array, tokens: tuple[int, int]) -> dict:
    """A pass's call's `inputs` with each token whose count does not reach the pass (`reached`, `[B]` a row's
    or `[1, T]` a mixed call's tokens') held out of it, invalid among its `tokens` `[B, S]` in the attention's
    metadata: the pass writes none of its cache entries."""
    metadata = inputs.get("attention_metadata") or AttentionMetadata()
    held = metadata.coordinates
    valid = jnp.ones(tokens, bool) if held is None or held.valid is None else held.valid
    valid = valid & (reached[:, None] if reached.ndim == 1 else reached)
    coordinates = (build_coordinates(tokens, valid=valid) if held is None
                   else dataclasses.replace(held, valid=valid))
    return {**inputs, "attention_metadata": dataclasses.replace(metadata, coordinates=coordinates)}


def _rows_kept(reached: jax.Array, ran, before, axis: int = 0):
    """`ran` where a count reaches the pass (`reached`, `[B]` a row's or `[1, T]` a mixed call's tokens'),
    `before` elsewhere, each leaf over its axes from `axis` as they hold its rows (and tokens; a walk's
    bank's after its blocks or lanes, `MemoryBank`); a leaf held otherwise `ran`, which a held token wrote
    nothing of (`_tokens_held`)."""
    def kept(new, old):
        if new.shape[axis:axis + reached.ndim] != reached.shape:
            return new
        laid = reached.reshape(*(1,) * axis, *reached.shape, *(1,) * (new.ndim - axis - reached.ndim))
        return jnp.where(laid, new, old)
    return jax.tree.map(kept, ran, before)


def window_taken(looped, runs: list[tuple[range, bool]]) -> bool:
    """Whether `looped`'s (`looping._Passes`) count given per call runs its cut as held passes and a window
    (`cut_window`): a cut of fewer passes than its later ones (`Loop.backprop_steps`), its later passes one
    run alike in their exits (`runs`, `exit_runs`), in a call that writes no cache (whose entries a pass's
    view names by its step) and captures no call (each a pass's own, a whole stack's exit norm its step
    norm, which one scan of every pass calls once a pass), keeps no midpoint, shares no cache, drives no pass
    of its own, draws no parameter and draws no stream a pass (`_draws_by_pass`)."""
    loop, model = looped.loop, looped.model
    window = loop.backprop_steps
    return (window is not None and window < loop.steps - 1 and len(runs) == 1 and looped.shared is None
            and looped.driven is None and looped.mid is None and not model.is_mutable_collection('cache')
            and not model.is_mutable_collection('intermediates')
            and not model.is_initializing() and not _draws_by_pass(looped))


def _draws_by_pass(looped) -> bool:
    """Whether its passes draw from a stream each (what its first pass drew, a mixer's own network's
    dropout among it, `_Passes.opened`; a training step's dropout masks, an adapter's, a quantized
    product's stochastic rounding, `_Passes.fixed`): one scan of every pass splits the step's key a pass
    (`_Passes.scan`), which two scans would split apart."""
    trace = _cache.QUANTIZED_TRACE.value
    return looped.draws or (looped.train and (looped.model.drops_masks or bool(adapter_dropout())
                                              or (trace is not None and trace.rounds_stochastically)))


def cut_window(looped, x, bank, count, thetas, theta, *, exits: bool):
    """`looped`'s later passes of a count `count` given per call from `x` and `bank`: those before the cut
    held (`held_passes`), their exits read after them (`held_exits`), then the window of the last
    `backprop_steps` (`window_passes`), each scan's sows published as one (`_published`); `thetas` the
    passes' θ rows (`looping._theta`'s) or None, `theta` the one every pass reads where they hold none. The
    state and bank the last pass left and the passes' exits, a row a later pass (`pass_rules.exit_buffers`),
    as `looping._Passes.scanned` leaves them."""
    model, steps = looped.model, range(1, looped.loop.steps)
    cut = count - looped.loop.backprop_steps
    kept = tuple(exits and kept for kept in (looped.exit_states, looped.exit_outputs, looped.gates_block))
    buffers = exit_buffers(model, x, len(steps), *kept)
    # A held pass's exit runs where a window's pass runs its own (`_Passes.stepped`), calls beside its calls.
    exiting = exits and looped.exiting
    held, held_bank, entering, sown = held_passes(looped, x, bank, cut, thetas, theta, keep=exiting)
    if entering is not None:
        buffers, coda = held_exits(looped, entering, cut, buffers)
        # A pass's exit runs before its block (`_Passes.stepped`): a module both call has its calls so.
        sown = _merged(coda, sown)
    # Where no pass is held, the window starts from the first pass's state, whose gradient it reads where
    # the count leaves no cut.
    x, bank = jax.tree.map(lambda held, own: jnp.where(cut > 1, held, own), (held, held_bank), (x, bank))
    state, window = window_passes(looped, x, bank, cut, thetas, theta, buffers, exits=exits)
    _published(looped, len(steps), cut, sown, window)
    return state, None


def held_passes(looped, x, bank, cut, thetas, theta, *, keep: bool):
    """The later passes before `cut` (a later pass's step, from 1) under one scan of every later pass the loop
    allows, each before the cut run from the state the one before left and every other skipped
    (`sown_switch`), every value it reads stopped (its parameters, its state, its θ, the call's inputs, the
    prelude's publications and the block's input), so no gradient reaches the scan and a backward pass
    transposes none of it. The state and bank the last held pass left; where `keep`, each held pass's
    entering state, its row its step less one (the exit of the pass before it, which `held_exits` reads);
    and its sows, stopped, a row a later pass, a skipped one's zero."""
    steps = range(1, looped.loop.steps)
    operands, theta = _stopped((looped.inputs, looped.prelude, looped.injected)), _stopped(theta)

    def later(module, carry, step_inputs):
        rows, step = step_inputs

        def held(module, carry):
            x, bank, entering = carry
            if entering is not None:
                entering = jax.lax.dynamic_update_index_in_dim(entering, x, step - 1, 0)
            (x, bank), _, _ = looped.stepped(module, (x, bank), theta if rows is None else rows, step=step,
                                             operands=operands, block=looped.pass_block, exits=False)
            return x, bank, entering

        skipped = (lambda module, carry: carry, held)
        return sown_switch((step < cut).astype(jnp.int32), skipped, module, carry), None

    reading = nn.map_variables(later, 'params', trans_in_fn=_stopped)
    entering = jnp.zeros((len(steps), *x.shape), x.dtype) if keep else None
    xs = (_stopped(thetas), jnp.arange(steps.start, steps.stop, dtype=jnp.int32))
    ((x, bank, entering), _), sown = _scanned(looped, reading, steps, _stopped((x, bank, entering)), xs)
    return *_stopped((x, bank, entering)), _stopped(sown)


def held_exits(looped, entering, cut, buffers: tuple) -> tuple[tuple, dict]:
    """`buffers` (`exit_buffers`) with each held pass's exit (`looping._Passes.exit_of`) at its row: read from
    its entering states `entering` (`held_passes`), stopped, under one scan of a row a later pass, outside
    the held passes' scan, so its coda, norm and gate take their gradients; a row past the held ones is
    dropped, its sows zero (`_masked`). Beside them its sows, a row a later pass."""
    steps = range(1, looped.loop.steps)

    def later(module, carry, step_inputs):
        state, step = step_inputs

        def exited(module):
            selected, output, gated = looped.exit_of(module, state, None, stop=True)
            return (selected if looped.exit_states else None, output if looped.exit_outputs else None, gated)

        return carry, _masked(looped, exited, step < cut)(module)

    stepping = nn.remat(fixed_remat(later)) if looped.loop.remat else later
    numbered = jnp.arange(steps.start, steps.stop, dtype=jnp.int32)
    (_, rows), sown = _scanned(looped, stepping, steps, (), (entering, numbered))
    held = numbered < cut
    return tuple(None if buffer is None else jnp.where(held.reshape(-1, *(1,) * (buffer.ndim - 1)),
                                                       row.astype(buffer.dtype), buffer)
                 for buffer, row in zip(buffers, rows, strict=True)), sown


def window_passes(looped, x, bank, cut, thetas, theta, buffers: tuple, *, exits: bool):
    """The last `backprop_steps` later passes, from `cut` on, under one scan of that many steps: at the cut
    its entering state and the exit of the pass before it stopped, as the cut stops them (`counted_branch`). A
    step before the first later pass (a count within the window) runs no pass where the window holds
    several, its block read gathered or where it lies: a switch hands its carry on, the parameters' gradients
    riding their taps (`pass_rules.gradient_taps`), as a count's skipped pass does
    (`looping._Passes.counted_step`), whose skipped branch's transpose is then the identity (row 17108: a
    window read where its block lies ran every step at every count). A window of one pass runs its one step
    under no branch, dropped at a count of one pass, its state and exit row those it was handed. Its sows
    unpublished either way (`_published`). Where the loop recomputes its passes (`Loop.remat`), the pass
    is checkpointed, not the step whose switch runs it, so its spans' endpoints are kept
    (`spanned.recomputed_pass`). Its state, bank and exits as `cut_window` leaves them, and its sows, a row a
    window step."""
    window = looped.loop.backprop_steps
    steps = cut + jnp.arange(window, dtype=jnp.int32)
    skips = window > 1
    taps = (gradient_taps(looped.model, looped.pass_stack(range(1, window + 1), stacked=True)[0].views)
            if skips else None)

    def passed(module, carry, rows, step):
        # The step's pass, its parameters read through their taps where a switch skips it (`taps_read`).
        x, bank, _, taps = carry
        at_cut = step == cut
        state, exited, _ = taps_read(looped.stepped, taps)(
            module, (x, bank), theta if rows is None else rows, step=step, exit_stop=at_cut,
            enter_stop=at_cut, block=looped.pass_block, exits=exits)
        return state, exited, taps_relayed(taps)

    passed = recomputed_pass(passed, looped.model) if looped.loop.remat else passed

    def later(module, carry, step_inputs):
        rows, step = step_inputs
        index = jnp.maximum(step - 1, 0)
        if skips:
            def ran(module, carry):
                state, exited, taps = passed(module, carry, rows, step)
                return (*state, exits_filled(carry[2], exited, index), taps)

            def switched(module, carry):
                return sown_switch((step >= 1).astype(jnp.int32), (lambda module, carry: carry, ran), module,
                                   carry)
            return taps_stopped(switched, carry[3])(module, carry), None
        x, bank, buffers, _ = carry
        valid = step >= 1
        state, exited, _ = passed(module, carry, rows, step)
        x, bank = jax.tree.map(lambda new, old: jnp.where(valid, new, old), state, (x, bank))
        exited = tuple(None if leaf is None else
                       jnp.where(valid, leaf.astype(buffer.dtype), jax.lax.dynamic_index_in_dim(
                           buffer, index, 0, keepdims=False))
                       for buffer, leaf in zip(buffers, exited, strict=True))
        return (x, bank, exits_filled(buffers, exited, index), None), None

    rows = None if thetas is None else jax.tree.map(
        lambda leaf: jnp.take(leaf, jnp.maximum(steps - 1, 0), axis=0), thetas)
    (state, _), sown = _scanned(looped, later, range(1, window + 1), (x, bank, buffers, taps), (rows, steps))
    return state[:3], sown


def _scanned(looped, later, steps: range, carry, xs):
    """`looped.scan` of `later` over `steps` whose sows stay out of the call's collections: its carry and
    outputs, and its sows stacked a row a step, which `_published` stitches."""
    stash: dict = {}

    def kept(view, variables):
        stash.update(variables)
        return {collection: dict(tree) for collection, tree in view.held.items()}

    return looped.scan(later, steps, carry, xs, kept=kept), stash


def _published(looped, length: int, cut, held, window) -> None:
    """The later passes' sows appended to the call's collections a pass at a time in pass order, as one scan
    of every pass appends them (`looping.PassStack.outside`): `held`'s rows (a row a later pass, a pass
    the held scan skipped zero) with the window's (`window`, a row a window step) at their passes' rows,
    a window step before the first later pass dropped; a pass past the window's last, which the count did
    not reach, sows in place of no held report (`sows_appended`'s `ran`, row 17129)."""
    rows = cut - 1 + jnp.arange(looped.loop.backprop_steps)
    at = jnp.where(rows >= 0, rows, length)
    ran = jnp.arange(length) <= rows[-1]

    def placed(base, own):
        if base is None:
            # A row a later pass, placed as the window's rows are on a mesh of Explicit axes.
            base = jnp.zeros((length, *own.shape[1:]), own.dtype,
                             out_sharding=explicit_placement(jax.typeof(own)))
        return base.at[at].set(own.astype(base.dtype), mode='drop')

    stitched = _merged(held, window, placed)
    if not isinstance(stitched, dict) or not stitched:
        return

    def appended(variables):
        out = {collection: dict(tree) for collection, tree in variables.items()}
        for collection, tree in stitched.items():
            kept = out.get(collection, {})
            for index in range(length):
                row = jax.tree.map(lambda leaf, index=index: leaf[index], tree)
                kept = sows_appended(kept, row, ran[index])
            out[collection] = kept
        return out

    nn.map_variables(lambda module: None, tuple(stitched), trans_out_fn=appended, mutable=True)(looped.model)


def _merged(base, own, combine=None) -> dict | tuple | jax.Array | None:
    """`base`'s sows with `own`'s, key by key: a site's calls, `base`'s then `own`'s, where `combine` is
    None (two scans' calls of one pass), else each call both hold combined (`combine`), one held alone kept
    or `own`'s alone placed (`combine(None, leaf)`)."""
    if isinstance(own, Mapping) or isinstance(base, Mapping):
        base, own = base or {}, own or {}
        return {name: _merged(base.get(name), own.get(name), combine) for name in {**base, **own}}
    if isinstance(own, tuple) or isinstance(base, tuple):
        if combine is None:
            return (*(base or ()), *(own or ()))
        base = base or (None,) * len(own)
        own = own or (None,) * len(base)
        return tuple(_merged(left, right, combine) for left, right in zip(base, own, strict=True))
    if own is None:
        return base
    return own if combine is None else combine(base, own)


def _masked(looped, function, valid):
    """`function(module)` with what it sows beside its state (its routers' loads, its attention's maxima,
    captures) zero where `valid` is false (`sown_where`)."""
    _, mapped = looped.pass_stack(range(1, 2), stacked=True)
    return sown_where(function, tuple(collection for collection in mapped if collection != 'cache'
                                      and looped.model.is_mutable_collection(collection)), valid)


def sown_where(function, collections: tuple[str, ...], valid: jax.Array):
    """`function(module, *args)` with what it writes into `collections` (each holding its own writes alone, a
    pass's view's) zero where `valid` is false, as a skipped pass's are (`sown_switch`): a reader weighs a
    pass by whether it ran (`ROUTER_RAN`)."""
    def dropped(variables):
        return jax.tree.map(lambda leaf: jnp.where(valid, leaf, jnp.zeros_like(leaf)), variables)

    if not collections:
        return function
    return nn.map_variables(function, collections, trans_out_fn=dropped, mutable=True)


def _stopped(tree):
    """`tree` with every float leaf cut from the gradient, every other leaf as it is."""
    return jax.tree.map(lambda leaf: jax.lax.stop_gradient(leaf) if isinstance(leaf, jax.Array)
                        and jnp.issubdtype(leaf.dtype, jnp.inexact) else leaf, tree)
