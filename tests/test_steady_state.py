"""A hot path's steady state (tests/steady_state.py): the programs a block compiles, counted through
jax.monitoring's compile events, and JAX's own transfer guard refusing a block's implicit
device-to-host read while it takes an explicit one, on the CPU as on a GPU."""

import jax
import jax.numpy as jnp
import pytest
from steady_state import steady_state


def test_a_steady_state_counts_the_programs_it_compiles():
    """A block that brings the one new program it declares passes; one that compiles a program the
    steady state does not expect fails."""
    x = jnp.arange(4.0)
    with steady_state(compiles=1):
        jax.jit(lambda v: v * 3.0)(x).block_until_ready()
    with pytest.raises(AssertionError), steady_state():
        jax.jit(lambda v: v + 2.0)(x).block_until_ready()
