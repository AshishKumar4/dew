"""The ordering rule's guard over every case of `step_memory.cases()`: what a device holds at the trainer
step's peak grows from two blocks to four by no more than the forward saves, the added blocks' gradients in
the dtype the update reads them and the one layer of unreduced weight gradients its reduce-scatters a layer
behind hold (`step_memory.holds`). Every case runs with the trainer's narrow copies, as a run takes them;
a step without them is guarded at depth by tests/test_layer_boundary.py's own case (every mixer whose case
here went red did so with the copies and without them alike, the choice the trainer's and no mixer's). CI
cuts its cases among tasks by their recorded seconds, as any file's."""

import pytest
from step_memory import cases, holds


@pytest.fixture(autouse=True)
def exact_oracle():
    """The step's memory alone, its kernels' derivations extracted greedily as a run's are
    (`Passes.checked` off): those derivations are the templates' own, which the template tests hold to the
    exact optimum (conftest's `exact_oracle`); solved here again, the oracle took most of a cold case's
    seconds."""
    import dataclasses

    from dew._cache import ALGEBRA

    with ALGEBRA(dataclasses.replace(ALGEBRA.value, checked=False)):
        yield


@pytest.mark.parametrize(("kind", "feature"), [pytest.param(kind, feature, id=f"{kind}-{feature}")
                                               for kind, feature in cases()])
def test_a_trainer_steps_backward_holds_no_layers_cotangents_past_its_layer(kind, feature):
    """`step_memory.holds` of the step, with the trainer's narrow copies."""
    holds(kind, feature, copies=True)
