"""A count of passes given per call whose gradient a cut truncates (`Loop.backprop_steps`), run as two scans:
the passes before the cut under one that differentiates nothing, every parameter it reads stopped, and the
last `backprop_steps` passes under one of that many steps and no branch, from wherever the count puts the cut
(row 16817). A backward pass transposes no conditional and saves residuals for the window's passes alone,
where one scan over every pass the loop allows switched each between skipped, held and run, and saved the run
branch's residuals for every pass, a skipped one's written as zeros.

What a held pass sows (its routers' loads, its attention's maxima) is kept as a constant: a router's balance
loss differentiates through the window's passes alone. Its exit, read from its stopped state, still trains
the coda, the norm and the gate: the held passes' entering states are kept, and their exits run after the
held scan under one scan of their own, outside it, each row past the held ones dropped (`_masked`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import linen as nn

from ..pass_rules import exit_buffers, exits_filled
from ..protocols import fixed_remat
from .loop_stopping import sown_switch


def counted_branch(step, passes, backprop_steps: int | None) -> jax.Array:
    """The branch later pass `step` of a count `passes` given per call takes (`looping._Passes.counted_step`,
    and tier 3's, `torchax_fallback._Seam.replayed`): 0, skipped, at or past `passes`; without
    `backprop_steps`, 1, run; with it, 1, run passing no gradient back, before the last `backprop_steps`
    passes the count allows, else 2, run."""
    if backprop_steps is None:
        return (step < passes).astype(jnp.int32)
    return jnp.where(step >= passes, 0, jnp.where(step < passes - backprop_steps, 1, 2)).astype(jnp.int32)


def window_taken(looped, runs: list[tuple[range, bool]]) -> bool:
    """Whether `looped`'s (`looping._Passes`) count given per call runs its cut as held passes and a window
    (`cut_window`): a cut of fewer passes than its later ones (`Loop.backprop_steps`), its later passes one
    run alike in their exits (`runs`, `exit_runs`), in a call that writes no cache (whose entries a pass's
    view names by its step), keeps no midpoint, shares no cache, drives no pass of its own and draws no
    parameter."""
    loop, model = looped.loop, looped.model
    window = loop.backprop_steps
    return (window is not None and window < loop.steps - 1 and len(runs) == 1 and looped.shared is None
            and looped.driven is None and looped.mid is None and not model.is_mutable_collection('cache')
            and not model.is_initializing())


def cut_window(looped, x, bank, count, thetas, theta, *, exits: bool):
    """`looped`'s later passes of a count `count` given per call from `x` and `bank`: those before the cut
    held (`held_passes`), their exits read after them (`held_exits`), then the window of the last
    `backprop_steps` (`window_passes`); `thetas` the passes' θ rows (`looping._theta`'s) or None, `theta`
    the one every pass reads where they hold none. The state and bank the last pass left and the passes'
    exits, a row a later pass (`pass_rules.exit_buffers`), as `looping._Passes.scanned` leaves them."""
    model, steps = looped.model, range(1, looped.loop.steps)
    cut = count - looped.loop.backprop_steps
    kept = tuple(exits and kept for kept in (looped.exit_states, looped.exit_outputs, looped.gates_block))
    buffers = exit_buffers(model, x, len(steps), *kept)
    held, held_bank, entering = held_passes(looped, x, bank, cut, thetas, theta, keep=any(kept))
    if entering is not None:
        buffers = held_exits(looped, entering, cut, buffers)
    # Where no pass is held, the window starts from the first pass's state, whose gradient it reads where
    # the count leaves no cut.
    x, bank = jax.tree.map(lambda held, own: jnp.where(cut > 1, held, own), (held, held_bank), (x, bank))
    return window_passes(looped, x, bank, cut, thetas, theta, buffers, exits=exits)


def held_passes(looped, x, bank, cut, thetas, theta, *, keep: bool):
    """The later passes before `cut` (a later pass's step, from 1) under one scan of every later pass the loop
    allows, each before the cut run from the state the one before left and every other skipped
    (`sown_switch`), every parameter read stopped and the state handed in stopped, so no gradient reaches the
    scan and a backward pass transposes none of it. The state and bank the last held pass left and, where
    `keep`, each held pass's entering state, its row its step less one (the exit of the pass before it,
    which `held_exits` reads)."""
    steps = range(1, looped.loop.steps)

    def later(module, carry, step_inputs):
        rows, step = step_inputs

        def held(module, carry):
            x, bank, entering = carry
            if entering is not None:
                entering = jax.lax.dynamic_update_index_in_dim(entering, x, step - 1, 0)
            (x, bank), _, _ = looped.stepped(module, (x, bank), theta if rows is None else rows, step=step,
                                             block=looped.pass_block, exits=False)
            return x, bank, entering

        skipped = (lambda module, carry: carry, held)
        return sown_switch((step < cut).astype(jnp.int32), skipped, module, carry), None

    reading = nn.map_variables(later, 'params', trans_in_fn=_stopped)
    entering = jnp.zeros((len(steps), *x.shape), x.dtype) if keep else None
    xs = (_stopped(thetas), jnp.arange(steps.start, steps.stop, dtype=jnp.int32))
    (x, bank, entering), _ = looped.scan(reading, steps, _stopped((x, bank, entering)), xs)
    return x, bank, entering


def held_exits(looped, entering, cut, buffers: tuple) -> tuple:
    """`buffers` (`exit_buffers`) with each held pass's exit (`looping._Passes.exit_of`) at its row: read from
    its entering states `entering` (`held_passes`), stopped, under one scan of a row a later pass, outside
    the held passes' scan, so its coda, norm and gate take their gradients; a row past the held ones is
    dropped, its sows zero (`_masked`)."""
    steps = range(1, looped.loop.steps)

    def later(module, carry, step_inputs):
        state, step = step_inputs
        valid = step < cut

        def exited(module):
            selected, output, gated = looped.exit_of(module, state, None, stop=True)
            return (selected if looped.exit_states else None, output if looped.exit_outputs else None, gated)

        return carry, _masked(looped, exited, valid)(module)

    stepping = nn.remat(fixed_remat(later)) if looped.loop.remat else later
    steps_in = jnp.arange(steps.start, steps.stop, dtype=jnp.int32)
    _, rows = looped.scan(stepping, steps, (), (entering, steps_in))
    held = (steps_in < cut).reshape(-1, *(1,) * (entering.ndim - 1))
    return tuple(None if buffer is None else jnp.where(held, row.astype(buffer.dtype), buffer)
                 for buffer, row in zip(buffers, rows, strict=True))


def window_passes(looped, x, bank, cut, thetas, theta, buffers: tuple, *, exits: bool):
    """The last `backprop_steps` later passes, from `cut` on, under one scan of that many steps and no branch:
    at the cut its entering state and the exit of the pass before it stopped, as the cut stops them
    (`counted_branch`); a step before the first later pass (a count within the window) run and
    dropped, its state, exit row and sows those it was handed (`_masked`). Its state, bank and exits as
    `cut_window` leaves them."""
    window = looped.loop.backprop_steps
    steps = cut + jnp.arange(window, dtype=jnp.int32)

    def later(module, carry, step_inputs):
        rows, step = step_inputs
        x, bank, buffers = carry
        valid, at_cut = step >= 1, step == cut

        def ran(module):
            return looped.stepped(module, (x, bank), theta if rows is None else rows, step=step,
                                  exit_stop=at_cut, enter_stop=at_cut, block=looped.pass_block, exits=exits)

        state, exited, _ = _masked(looped, ran, valid)(module)
        x, bank = jax.tree.map(lambda new, old: jnp.where(valid, new, old), state, (x, bank))
        index = jnp.maximum(step - 1, 0)
        exited = tuple(None if leaf is None else
                       jnp.where(valid, leaf.astype(buffer.dtype), jax.lax.dynamic_index_in_dim(
                           buffer, index, 0, keepdims=False))
                       for buffer, leaf in zip(buffers, exited, strict=True))
        return (x, bank, exits_filled(buffers, exited, index)), None

    stepping = nn.remat(fixed_remat(later)) if looped.loop.remat else later
    rows = None if thetas is None else jax.tree.map(
        lambda leaf: jnp.take(leaf, jnp.maximum(steps - 1, 0), axis=0), thetas)
    (x, bank, buffers), _ = looped.scan(stepping, range(1, window + 1), (x, bank, buffers), (rows, steps))
    return (x, bank, buffers), None


def _masked(looped, function, valid):
    """`function(module)` with what it sows beside its state (its routers' loads, its attention's maxima,
    captures) zero where `valid` is false, as a skipped pass's are (`sown_switch`): a reader weighs a pass by
    whether it ran (`ROUTER_RAN`)."""
    _, mapped = looped.pass_stack(range(1, 2), stacked=True)
    sown = tuple(collection for collection in mapped
                 if collection != 'cache' and looped.model.is_mutable_collection(collection))

    def dropped(variables):
        return jax.tree.map(lambda leaf: jnp.where(valid, leaf, jnp.zeros_like(leaf)), variables)

    return nn.map_variables(function, sown, trans_out_fn=dropped, mutable=True) if sown else function


def _stopped(tree):
    return jax.tree.map(jax.lax.stop_gradient, tree)
