"""Check 1 over windows of stacked draws (`over_windows`, `windows`) and an arm declared to vary from run to
run around them (`run_to_run`): a site's own draws stacked and every arm taking them, each window one draw's
program, and the arms' policies kept through the loop."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_no_windows_are_refused():
    """A seed of no windows, or an arm given none, is no draw."""
    from reference_error import over_windows, windows

    with pytest.raises(ValueError):
        windows(lambda seed: (np.zeros(2),), 0)
    with pytest.raises(ValueError):
        over_windows(jax.jit(lambda x: x))(np.zeros((0, 2), np.float32))


def test_each_window_runs_one_draws_program_compiled_once():
    """Each window calls the program one draw compiles, traced once for all of them over host and JAX
    leaves alike, and never a batched one: an arm whose batching rule computes otherwise gives each
    window one draw's output."""
    from reference_error import over_windows, windows

    traces = []

    @jax.custom_batching.custom_vmap
    def arm(x, y):
        traces.append((x.shape, y.shape))
        return x + y

    @arm.def_vmap
    def batched(axis_size, in_batched, x, y):
        return x + y + 1, in_batched[0]

    def draw(seed):
        return np.full(2, seed, np.float32), jnp.full(2, seed, jnp.float32)

    found = over_windows(jax.jit(arm))(*windows(draw, 5)(1))
    np.testing.assert_array_equal(found, np.repeat(2 * np.arange(5, 10, dtype=np.float32)[:, None], 2, 1))
    assert traces == [((2,), (2,))]
