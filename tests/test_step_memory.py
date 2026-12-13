"""The ordering rule's guard over every case of `step_memory.cases()`: what a device holds at the trainer
step's peak grows from two blocks to four by no more than the forward saves, the added blocks' gradients in
the dtype the update reads them and the one layer of unreduced weight gradients its reduce-scatters a layer
behind hold (`step_memory.holds`). CI cuts its cases among tasks by their recorded seconds, as any file's."""

import pytest
from step_memory import cases, holds


@pytest.mark.parametrize(("kind", "feature", "copies"), [
    pytest.param(kind, feature, copies, id=f"{kind}-{feature}-{'copies' if copies else 'no copies'}")
    for kind, feature in cases() for copies in (True, False)])
def test_a_trainer_steps_backward_holds_no_layers_cotangents_past_its_layer(kind, feature, copies):
    """`step_memory.holds` of the step, with the trainer's narrow copies or without them: every case went red
    in CI or a ledger row cites it (rows 10905-10943, train 1154's reds; the nGPT cases red on main at
    829caf4ff)."""
    holds(kind, feature, copies)
