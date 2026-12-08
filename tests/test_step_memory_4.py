"""The ordering rule's guard, the cases this file holds of `step_memory.cases()` (`step_memory.shard(4)`):
what a device holds at the trainer step's peak grows from two blocks to four by no more than the forward
saves, the added blocks' gradients in the dtype the update reads them and the one layer of unreduced weight
gradients its reduce-scatters a layer behind hold (`step_memory.holds`)."""

import pytest
from step_memory import holds, shard


@pytest.mark.parametrize(("kind", "feature", "copies"), [
    pytest.param(kind, feature, copies, id=f"{kind}-{feature}-{'copies' if copies else 'no copies'}")
    for kind, feature, copies in shard(4)])
def test_a_trainer_steps_backward_holds_no_layers_cotangents_past_its_layer(kind, feature, copies):
    """`step_memory.holds` of the step, with the trainer's narrow copies or without them."""
    holds(kind, feature, copies)
