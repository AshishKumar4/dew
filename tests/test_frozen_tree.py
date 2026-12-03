"""A run holds one frozen tree, shared with its objective: the compiled step takes the frozen tree
(`variables[FROZEN]`) as an argument of its own, never donated and never returned
(`dew.state.apart`), so the frozen leaves a LoRA run starts from are the objective's held
arrays, fresh or placed, through every step and through the plan's timing of its candidates; a
frozen leaf an objective's init builds is the state's own, placed as it starts fresh."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from model_support import attending

from dew.batch import FROZEN, TEXT_KEY
from dew.interop import Pretrained
from dew.lora import LoRA
from dew.objectives.lm import LMObjective
from dew.training import MeshSpec, Trainer

LLAMA = Path(__file__).resolve().parent / "fixtures" / "hf" / "llama-tiny"


def adapted(placed: bool = False) -> LMObjective:
    """A language objective over the tiny Llama with a LoRA adapter, its base the frozen tree, loaded
    onto the mesh where `placed` (each leaf where the trainer's state keeps it), else on one device."""
    source = Pretrained.load(LLAMA, dtype="float32", max_seq_len=16,
                             mesh=MeshSpec() if placed else None)
    return LMObjective(source.adapt(LoRA(rank=2, modules=("q_proj", "v_proj")), key=0), 8, ema_decay=None)


def batch():
    return {TEXT_KEY: jnp.asarray(np.random.default_rng(0).integers(0, 256, (8, 9)), jnp.int32)}


def frozen_ids(tree) -> set[int]:
    return {id(leaf) for leaf in jax.tree.leaves(tree)}


@attending("reference")
@pytest.mark.parametrize("placed", [False, True])
def test_a_runs_frozen_tree_is_its_objectives_held_arrays_through_every_step(placed):
    """The frozen leaves of a state built from the objective's held tree, fresh (`initial_state`) or
    placed on a mesh (`place`) from a source loaded onto it, are the held arrays themselves; two
    compiled steps leave them so,
    none deleted, while the adapter's factors move; and the compiled step's outputs hold no frozen
    leaf, its output bytes less than the frozen tree's alone."""
    objective = adapted(placed)
    trainer = (Trainer(objective, optax.sgd(0.1), key=jax.random.key(5), mesh=MeshSpec()) if placed
               else Trainer(objective, optax.sgd(0.1), key=jax.random.key(5)))
    state = trainer.place()[0] if placed else trainer.initial_state()
    held = objective.held_variables()
    assert held is not None and FROZEN in held
    assert frozen_ids(state.variables[FROZEN]) == frozen_ids(held[FROZEN])
    rows = batch()
    step = trainer.compile(state, rows)
    started = jax.tree.map(np.asarray, state.variables["params"])
    for _ in range(2):
        state = step(state, rows)[0]
    assert frozen_ids(state.variables[FROZEN]) == frozen_ids(held[FROZEN])
    assert not any(leaf.is_deleted() for leaf in jax.tree.leaves(held[FROZEN]))
    assert any(not np.array_equal(np.asarray(after), before) for after, before in zip(
        jax.tree.leaves(state.variables["params"]), jax.tree.leaves(started), strict=True))
    assert trainer.executable is not None
    frozen_bytes = sum(leaf.nbytes for leaf in jax.tree.leaves(held[FROZEN]))
    analysis = trainer.executable.memory_analysis()
    assert analysis is not None and analysis.output_size_in_bytes < frozen_bytes


@attending("reference")
def test_trial_runs_of_a_plan_leave_the_frozen_tree_whole():
    """Two trial runs of a plan's step, as AutoPGLE's profile takes them (`planning.Trials.run`), each
    step a copy of the moving state and delete it, then restore it: the frozen tree the run and its
    objective share is the same arrays after the trials, none deleted."""
    objective = adapted(placed=True)
    trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(5), mesh=MeshSpec())
    state = trainer.place()[0]
    held = objective.held_variables()
    assert held is not None
    from dew.training.planning import Trials

    rows = batch()
    trials = Trials(state, rows)
    step = trainer.compile(state, rows)
    for _ in range(2):
        trials.run(lambda trial: jax.block_until_ready(step(trial, rows)))
    assert frozen_ids(trials.state.variables[FROZEN]) == frozen_ids(held[FROZEN])
    assert not any(leaf.is_deleted() for leaf in jax.tree.leaves(held[FROZEN]))


