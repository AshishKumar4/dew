"""Decode writes through the recurrence template and the reference step."""

import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import recurrence


def test_a_write_gate_without_the_delta_rule_scales_what_the_token_writes():
    """Without the delta rule a write gate is an input gate: a zero gate writes nothing, so a zero
    state stays zero and the output is zero, in the launch and in its XLA form."""
    hooks = recurrence.Hooks(decay='none', delta=False, write_gate=True)
    # A warpgroup's keys, as the launch steps them (`templates.recurrence.step.fits`).
    ones = jnp.ones((2, 1, 128))
    given = recurrence.Step(jnp.zeros((2, 1, 128, 128)), query=ones, key=ones, value=ones,
                            beta=jnp.zeros((2, 1)))
    for step in (recurrence.step, recurrence.step_reference):
        out, _, state = step(hooks, given)
        np.testing.assert_array_equal(np.asarray(out), 0.0)
        np.testing.assert_array_equal(np.asarray(state), 0.0)
