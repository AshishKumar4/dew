"""Optimizers that hold an update back on some calls, as their states tell it (row 1870).

`optax.MultiSteps` and `optax.apply_every` apply no update on some calls, and over the whole update each
says by its state which call applied one. The trainer counts its clocks, its update count, its average
and its committed tokens by the updates applied (`update_applied`), keeps the tokens of a held call
waiting (`waiting`) and drops a skipped one's (`update_status`), and refuses an optimizer whose state does
not say (`refuse_untold`).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax


class _Hold(NamedTuple):
    """How a wrapper that holds an update back on some calls tells it by its state, from its state before
    and after a call: whether the call applied one (`applied`), and whether it took its input in, to
    apply now or later (`taken`), false where the wrapper skipped it."""

    name: str
    applied: Callable[[Any, Any], jax.Array]
    taken: Callable[[Any, Any], jax.Array]
    clock: Callable[[Any], jax.Array]
    """The inputs the wrapper's state holds taken since it last applied an update, 0 where it holds none: a
    scalar, which the host reads without its held sums (`held_clocks`)."""


@functools.cache
def _holds() -> Mapping[type, _Hold]:
    """The wrappers that hold an update back on some calls and say by their state which call applied
    one, by their states' types: `optax.MultiSteps`, whose gradient step moves as it applies one, and
    `optax.apply_every`, whose count comes back to 0 as it does. Optax names `apply_every`'s type only
    through its state, made here abstractly, so no backend opens."""
    every = type(jax.eval_shape(optax.apply_every().init, ()))
    return {
        # A skipped input (`should_skip_update_fn`) moves neither its mini-step nor its gradient step.
        optax.MultiStepsState: _Hold(
            "optax.MultiSteps", lambda before, after: after.gradient_step != before.gradient_step,
            lambda before, after: (after.gradient_step != before.gradient_step)
            | (after.mini_step != before.mini_step), lambda state: state.mini_step),
        every: _Hold("optax.apply_every", lambda before, after: after.count == 0,
                     lambda before, after: jnp.asarray(a=True), lambda state: state.count),
    }


@functools.cache
def _passed_through() -> Mapping[type, str]:
    """The wrappers whose update is their inner optimizer's, by their states' types, each with the field
    that holds the inner optimizer's state: a held update under one is still the whole update."""
    from dew.optim import PowerProfilesState

    return {optax.InjectHyperparamsState: "inner_state", optax.InjectStatefulHyperparamsState: "inner_state",
            PowerProfilesState: "inner", PhasedState: "inner"}


def holds_state(opt_state: optax.OptState, kind: type | tuple[type, ...]) -> bool:
    """Whether `opt_state` holds a state of `kind` (a transform's state type), however its optimizer
    composes the transform: a run reads what that transform asks of its step from it."""
    return any(isinstance(node, kind) for node in jax.tree.leaves(
        opt_state, is_leaf=lambda node: isinstance(node, kind)))


def holds_back(opt_state: optax.OptState) -> bool:
    """Whether the optimizer whose state is `opt_state` holds its whole update back on some calls."""
    return bool(_outermost(opt_state))


def update_status(before: optax.OptState, after: optax.OptState) -> tuple[jax.Array, jax.Array]:
    """Read both clocks in one walk. An optimizer can take an input without applying an update,
    or skip it entirely. Only applied updates advance the model and its averages."""
    applied = taken = jnp.ones((), jnp.bool_)
    table = _holds()
    for previous, current in zip(_outermost(before), _outermost(after), strict=True):
        rule = table[type(current)]
        applied &= rule.applied(previous, current)
        taken &= rule.taken(previous, current)
    return applied, taken


def update_applied(before: optax.OptState, after: optax.OptState) -> jax.Array:
    return update_status(before, after)[0]


def held_clocks(opt_state: optax.OptState) -> list[jax.Array]:
    """The inputs each wrapper that holds updates back in `opt_state` holds since it last applied one
    (`_Hold.clock`), none where no wrapper holds updates back."""
    table = _holds()
    return [table[type(state)].clock(state) for state in _outermost(opt_state)]


def input_held(opt_state: optax.OptState) -> jax.Array:
    """Whether the optimizer whose state is `opt_state` holds an input it took but has applied no update of
    yet: an `optax.MultiSteps` window part filled; false where none holds updates back."""
    held = jnp.asarray(a=False)
    for clock in held_clocks(opt_state):
        held = held | (clock != 0)
    return held


class PhasedState(NamedTuple):
    """The state of an optimizer whose conditional masks route each update to one of the networks it
    alternates (`phased`)."""

    inner: optax.OptState


def phased(transform: optax.GradientTransformation) -> optax.GradientTransformationExtraArgs:
    """`transform`, whose conditional masks (`optax.conditionally_mask`) route each update to exactly one of
    the networks it alternates, as an objective's complementary phases do (`Objective.optimizer`): its
    update is `transform`'s, and the trainer counts each call an applied update, where it refuses a mask
    it cannot see apply some network's update (`refuse_untold`)."""
    inner = optax.with_extra_args_support(transform)

    def init_fn(params):
        return PhasedState(inner.init(params))

    def update_fn(updates, state, params=None, **extra_args):
        updates, held = inner.update(updates, state.inner, params, **extra_args)
        return updates, PhasedState(held)

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def waiting(opt_state: optax.OptState, *, owned: bool = False) -> jax.Array | None:
    """The tokens a fresh run's state holds waiting for an update the optimizer whose state is
    `opt_state` holds back, or a step of the run's own (`owned`, `Trainer`'s `step`) commits at a later
    call (`TrainState.deferred`): none yet, two uint32 words; None for an optimizer that applies every
    update under Dew's step."""
    return jnp.zeros((2,), jnp.uint32) if owned or holds_back(opt_state) else None


_WHOLE = ("hold the whole update back: optax.MultiSteps(optimizer, k), or optax.chain(optimizer, "
          "optax.apply_every(k)); or accumulate gradients with Trainer(accumulation=k)")
"""The compositions whose held updates the trainer counts by, which a refusal names."""


def refuse_untold(opt_state: optax.OptState) -> None:
    """Refuse an optimizer, by its state `opt_state`, that holds an update back where its state does not
    say which call applied one, naming the composition and the one the trainer counts by (`_WHOLE`):
    `optax.apply_if_finite`, which applies a non-finite update past its `max_consecutive_errors`
    unrecorded; `optax.conditionally_mask` anywhere but where `phased` says it routes each update to one
    network, whose condition its state does not hold; and a wrapper that holds updates back anywhere but
    over the whole update (`_outermost`): within another, under a mask, a partition or a condition,
    before a later transform in a chain, or within a wrapper the trainer does not know passes its update
    through."""
    _outermost(opt_state, refuse=True)


def _outermost(opt_state: optax.OptState, *, refuse: bool = False) -> list:
    """The states of the wrappers in `opt_state` that hold the whole update back (`_holds`): the optimizer
    itself, the last of a chain's transforms (`optax.chain`, `optax.named_chain`), or one under a wrapper
    whose update is its inner optimizer's (`_passed_through`); where `refuse`, every other place one holds
    updates back refused (`refuse_untold`). One walk of the state's composition for both."""
    holds, passed = _holds(), _passed_through()
    whole: list = []

    def refused(composition: str, instead: str = _WHOLE) -> ValueError:
        return ValueError(f"the optimizer holds updates back where its state does not say which call "
                          f"applied one: {composition}; {instead}")

    def visit(node, where: str | None, routed: bool) -> None:
        if isinstance(node, optax.ApplyIfFiniteState) and refuse:
            raise refused("optax.apply_if_finite", "drop non-finite steps with a dynamic loss scale "
                          "(Numerics(loss_scaling='dynamic')), which leaves a non-finite attempt "
                          "uncounted and draws its next one afresh")
        if isinstance(node, optax.ConditionallyMaskState) and not routed and refuse:
            raise refused("optax.conditionally_mask", "alternate networks under dew.held_updates.phased, "
                          "which routes each update to one of them, or hold updates back with "
                          "optax.MultiSteps")
        if isinstance(node, tuple(holds)):
            name = holds[type(node)].name
            if where is not None:
                raise refused(f"{name} {where}")
            whole.append(node)
            if refuse:
                for field in node:
                    visit(field, f"within {name}", routed)
            return
        if type(node) in passed:
            visit(getattr(node, passed[type(node)]), where, routed or isinstance(node, PhasedState))
            return
        if not refuse:
            # A validated chain can hold back an update only at its end. Its normal step
            # never has to traverse the moment trees of the other transformations.
            if type(node) in (tuple, list) and node:
                visit(node[-1], None, routed)
            elif isinstance(node, dict) and node:
                visit(next(reversed(node.values())), None, routed)
            return
        if isinstance(node, (optax.MaskedState, optax.PartitionState)):
            inner = "under optax.masked" if isinstance(node, optax.MaskedState) else "under optax.partition"
            for field in node:
                visit(field, inner, routed)
            return
        if isinstance(node, (optax.ConditionallyMaskState, optax.ConditionallyTransformState)):
            for field in node:
                visit(field, "under a condition (optax.conditionally_mask, optax.conditionally_transform)",
                      routed)
            return
        if type(node) in (tuple, list) or isinstance(node, dict):
            members = node.values() if isinstance(node, dict) else node
            for index, member in enumerate(members):
                visit(member, where if index == len(members) - 1 else "before a later transform in its chain",
                      routed)
            return
        if isinstance(node, tuple):
            unknown = (f"within {type(node).__name__}, which the trainer does not know passes its update "
                       "through")
            for field in node:
                visit(field, unknown if where is None else where, routed)

    visit(opt_state, None, routed=False)
    return whole
