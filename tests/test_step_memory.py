"""The ordering rule's guard over every case of `step_memory.cases()`: what a device holds at the trainer
step's peak grows from two blocks to four by no more than the forward saves, the added blocks' gradients in
the dtype the update reads them and the one layer of unreduced weight gradients its reduce-scatters a layer
behind hold (`step_memory.holds`). Every case runs with the trainer's narrow copies, as a run takes them;
the attention blocks of each feature run without them too, whose choice is the trainer's and no mixer's
(every mixer whose case went red did so with the copies and without them alike). CI cuts its cases among
tasks by their recorded seconds, as any file's."""

import pytest
from step_memory import cases, holds


@pytest.mark.parametrize(("kind", "feature", "copies"), [
    pytest.param(kind, feature, copies, id=f"{kind}-{feature}-{'copies' if copies else 'no copies'}")
    for kind, feature in cases() for copies in ((True, False) if kind == "attention" else (True,))])
def test_a_trainer_steps_backward_holds_no_layers_cotangents_past_its_layer(kind, feature, copies):
    """`step_memory.holds` of the step, with the trainer's narrow copies or, for attention's blocks, without
    them."""
    holds(kind, feature, copies)
