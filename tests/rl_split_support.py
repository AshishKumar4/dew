"""Shared helpers for control PPO and Dreamer filled-batch and split-step tests."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax
from recording import bits

from dew.distributed.placement import MeshSpec
from dew.training import Trainer


def sequence_learned_bits(state) -> list[np.ndarray]:
    """Host arrays of `state`'s learned and optimizer-held trees (`variables`, `opt_state`, `ema`,
    `updates`), apart from attempt counters (`step`, `microstep`) and transient window buffers."""
    checked = bits((state.variables, state.opt_state, state.ema, state.updates))
    for leaf in checked:
        if jnp.issubdtype(leaf.dtype, jnp.inexact):
            assert bool(jnp.all(jnp.isfinite(leaf)))
    return checked


def nudged_tree(tree, seed: int, scale: float = 0.4):
    """`tree` with normal perturbations on every floating leaf so zero-initialized heads vary."""
    leaves, structure = jax.tree.flatten(tree)
    keys = jax.random.split(jax.random.key(seed), len(leaves))
    moved = [leaf + scale * jax.random.normal(key, leaf.shape, leaf.dtype)
             if jnp.issubdtype(leaf.dtype, jnp.floating) else leaf
             for leaf, key in zip(leaves, keys, strict=True)]
    return jax.tree.unflatten(structure, moved)


def _step_case(compiled, initial, data):
    out_state, out_loss, out_metrics, *_ = compiled(jax.tree.map(jnp.copy, initial), data)
    return out_state, sequence_learned_bits(out_state), np.asarray(out_loss), jax.device_get(out_metrics)


def assert_sequence_filled_invariants(objective, filled, corrupted, repeats, *, splits=(1, 2),
                                      nudge: bool = False) -> None:
    """Assert through `Trainer.compile` at each `split` that `filled` and `corrupted` (differing in filler
    rows, including NaNs) step to bit-identical learned state, loss and metrics, and `repeats` (`VALID_ROWS`
    all False) commits no update while advancing attempt clocks."""
    mesh = MeshSpec().build(jax.devices()[:1])
    for split in splits:
        trainer = Trainer(objective, optax.adam(1e-2), key=jax.random.key(3), split=split,
                          checkpoints=None, tracker=None)
        trainer.device_mesh = mesh
        initial = trainer.initial_state()
        if nudge:
            initial = initial.replace(variables={**initial.variables,
                                                 "params": nudged_tree(initial.variables["params"], 17)})
        compiled = trainer.compile(initial, filled)
        _, first_bits, first_loss, first_metrics = _step_case(compiled, initial, filled)
        _, other_bits, other_loss, other_metrics = _step_case(compiled, initial, corrupted)
        jax.tree.map(np.testing.assert_array_equal, (first_bits, first_loss, first_metrics),
                     (other_bits, other_loss, other_metrics))
        idle_state, idle_bits, idle_loss, _ = _step_case(compiled, initial, repeats)
        assert (int(idle_state.updates), int(idle_state.step), int(idle_state.microstep)) == (0, 1, split)
        assert float(idle_loss) == 0.0
        jax.tree.map(np.testing.assert_array_equal, idle_bits, sequence_learned_bits(initial))


class SplitAndWhole:
    """Paired SGD steps of `objective` at `rate`, a `split=2` one over `filled_template`'s shape and a
    `split=1` one over `template`'s, for a check of their updates: the whole step's start and the update's
    example key (`update_key`) known at once, for the truth, and each step compiled at its first call, in
    the arithmetic its check runs its arms in (`summed_as_run`), not the suite's wide one (audit PT02)."""

    def __init__(self, objective, rate: float, run_key: jax.Array, template, filled_template):
        from dew.objectives.base import EXAMPLE_STREAM

        mesh = MeshSpec().build(jax.devices()[:1])
        self._trainers = {split: Trainer(objective, optax.sgd(rate), key=run_key, split=split, mesh=mesh,
                                         checkpoints=None, tracker=None) for split in (2, 1)}
        self._templates = {2: filled_template, 1: template}
        self._starts = {split: trainer.initial_state() for split, trainer in self._trainers.items()}
        self.whole_start = self._starts[1]
        self.update_key = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(
            self._starts[2].key, EXAMPLE_STREAM), 0), 0)
        self._steps = {}

    def stepped(self, split: int, batch, *, variables=None, ema=None):
        """The state after one step at `split` (2 or 1) over `batch` from its start, the collections of
        `variables` and the `ema` given in place of its own, compiled at its first call."""
        if split not in self._steps:
            start = self._starts[split]
            step = self._trainers[split].compile(start, self._templates[split])
            if split == 2:
                # The split start holding the window its step builds, once (its first call's): a call per
                # seed over it steps alone, building none (an eval_shape of the objective's batch statistics
                # each, row 7849). A step a window long leaves its window committed, holding no microbatch
                # (`Accumulation.fill` 0), whose next first microbatch replaces what it left; the start
                # takes it.
                ran = step(jax.tree.map(jnp.copy, start), self._templates[split])[0]
                window, size = ran.accumulation, ran.window_size
                assert window is not None and window.fill is not None and size is not None
                assert (int(size), int(window.fill)) == (2, 0), "a step a window long left its window open"
                self._starts[split] = dataclasses.replace(start, accumulation=ran.accumulation,
                                                          window_size=ran.window_size)
            self._steps[split] = step
        start = self._starts[split]
        given = dataclasses.replace(start, variables={**start.variables, **(variables or {})},
                                    ema=start.ema if ema is None else ema)
        return self._steps[split](jax.tree.map(jnp.copy, given), batch)[0]
