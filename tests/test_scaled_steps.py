"""A dynamically scaled step's acceptance: an accepted step is the unscaled run's, bit for bit, and a
rejected one leaves no trace, its choice read on the loss and gradient alone (row 6748)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from dew.objectives.base import Aux, EMASpec, Objective
from dew.training import Trainer, TrainerAdvanced


class ScaledObjective(Objective):
    """loss = scale * sum(w^2), with the scale carried by the batch so that
    one batch overflows the scaled float32 loss while the params stay sane."""

    def __init__(self):
        self.ema = EMASpec(decay=lambda step: 0.5)

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.ones((2,))}}

    def loss(self, variables, batch, step):
        return jnp.sum(variables["params"]["w"] ** 2) * batch["scale"][0], Aux({})


def test_a_rejected_dynamic_scale_step_leaves_adams_state_as_it_was():
    """A scaled step whose loss is not finite, under Adam, leaves the parameters, their average and the
    optimizer's count and moments bit for bit as they were: the optimizer takes no step for it, not even one
    of zero gradient (row 6748, the choice read on the loss and gradient alone)."""
    trainer = Trainer(ScaledObjective(), optax.adam(.1), key=jax.random.key(0),
                      advanced=TrainerAdvanced(dynamic_scale=True))
    state = trainer.initial_state()
    good = {"scale": jnp.ones((jax.device_count(),), jnp.float32)}
    bad = {"scale": jnp.full((jax.device_count(),), 1e35, jnp.float32)}
    step = trainer.compile(state, good)
    state, *_ = step(state, good)
    before = jax.device_get((state.variables, state.ema, state.opt_state))
    state, _, _, _, accepted, _ = step(state, bad)
    assert not bool(accepted)
    for got, kept in zip(jax.tree.leaves(jax.device_get((state.variables, state.ema, state.opt_state))),
                         jax.tree.leaves(before), strict=True):
        np.testing.assert_array_equal(got, kept)


@pytest.mark.parametrize("split", [1, 2])
def test_a_scaled_steps_state_report_names_the_leaf_its_committed_state_holds(split):
    """A scaled step whose update overflows its state reports its committed state's first leaf not finite
    and how many are not, as the state it leaves holds them, whatever microbatches it steps in: a step of
    two parts reports its last part's, where the two parts' reports were summed and named another leaf
    (row 8269)."""
    from dew.nn.finite import checked

    trainer = Trainer(ScaledObjective(), optax.sgd(1e30), key=jax.random.key(0),
                      advanced=TrainerAdvanced(dynamic_scale=True),
                      split=split)
    state = trainer.initial_state()
    huge = {"scale": jnp.full((split * jax.device_count(),), 5e9, jnp.float32)}
    state, _, _, _, accepted, committed = trainer.compile(state, huge)(state, huge)
    assert bool(accepted)
    finite = [bool(np.all(np.isfinite(np.asarray(leaf)))) for leaf in jax.tree.leaves(checked(state))]
    assert np.asarray(committed.unfinite_state).tolist() == [finite.index(False), finite.count(False)]
