"""Nested-derivative contracts of the samplers' seams: the flow time shift and a guided prediction (ledger
2641; the harness is tests/contract_support.py)."""

import jax
import jax.numpy as jnp
import numpy as np
from contract_support import assert_drawn_contract, contract_draw, normal_draw

from dew.diffusion.schedules.flow import time_shift


def test_a_time_shift_holds_every_order():
    """`schedules.flow.time_shift` (its derivative in the regular form): every order finite wherever float64
    is a normal float32 and the plain shifted time, shift t / (1 + (shift - 1) t), is, over times in (0, 1],
    its domain, a grid's last reaching 0; a time past 1 is no time of a schedule's."""
    def plain(t):
        return 3.0 * t / (1 + 2.0 * t)

    def inputs(seed, scale):
        """A seed's times in [0, 1] and their direction at `scale`, and its cotangent."""
        drawn = np.random.default_rng((2644, seed))
        times = jnp.asarray(np.r_[0.0, drawn.uniform(1e-3, 1.0, (8,))] * scale, jnp.float32)  # a grid's 0 too
        along = jnp.asarray(drawn.standard_normal(9) * scale, jnp.float32)
        return (times,), (along,), jnp.asarray(drawn.standard_normal(9), jnp.float32)

    assert_drawn_contract(lambda t: time_shift(3.0, t), inputs, 1.0, "a time shift",
                          truth_fn=plain, plain_fn=plain)


def test_a_tabled_steps_linear_form_holds_every_order():
    """`solvers.common._weighted` (a tabled step's linear form, a history difference weighed by its own map,
    its weights' derivative the walk's times' as a term of no value): every order on par with its float64
    truth and the plain form, w0 x + w1 (a - b), at ordinary values, its weights moving with the times as its
    terms with the sample, the mixed orders among them (train 1519's P-F3)."""
    from jax import lax

    from dew.sampling.solvers.common import _apart, _weighted

    def linear(timed, x, a, b):
        row = jnp.stack([lax.stop_gradient(timed), jnp.zeros_like(timed), jnp.zeros_like(timed)], axis=-1)
        return _weighted(row, [x, _apart(a, b)], timed)

    def plain(timed, x, a, b):
        return timed[0] * x + timed[1] * (a - b)

    drawn = contract_draw(1519, ((2,), (9,), (9,), (9,)), (9,))

    assert_drawn_contract(linear, drawn, 1.0, "a tabled step's linear form", truth_fn=plain,
                          plain_fn=plain)


def test_a_guided_prediction_holds_every_order():
    """`guidance.guide` (`_guided`, a custom JVP: the conditional exactly at a unit scale, the affine
    combination's derivative at every scale): every order finite wherever float64 is a normal float32 and the
    combination as written, unconditional + scale (conditional - unconditional), is, a row's scale one."""
    from dew.sampling import guidance

    scale = jnp.asarray([1.0, 3.5, -0.5, 7.5], jnp.float32)

    def affine(conditional, unconditional, scale):
        return unconditional + scale[:, None] * (conditional - unconditional)

    def inputs(seed, at):
        """A seed's predictions and their direction at `at`, its rows' scales as fixed, and its cotangent."""
        drawn, unguided = normal_draw((2298, seed), (4, 5), (4, 5), scale=at)
        along = (*normal_draw((2299, seed), (4, 5), (4, 5), scale=at), *normal_draw((2300, seed), (4,)))
        return (drawn, unguided, scale), along, normal_draw((2301, seed), (4, 5))[0]

    assert_drawn_contract(guidance.guide, inputs, 1.0, "a guided prediction", truth_fn=affine,
                          plain_fn=affine)

    # The endpoints' predictions are exact and a combination within float32's range is finite, where the
    # affine form loses the one and overflows on the way to the other; so is its direction's.
    ends = jnp.asarray([[1.0], [-0.0], [2.0 ** 127], [1.0]], jnp.float32)
    others = jnp.asarray([[2.0 ** 30], [3.0], [-2.0 ** 127], [2.0]], jnp.float32)
    scales = jnp.asarray([1.0, 1.0, 0.25, 4.0], jnp.float32)
    large = jnp.asarray([[1.0], [1.0], [1.0], [1e38]], jnp.float32)
    value, moved = jax.jvp(lambda c, u: guidance.guide(c, u, scales), (ends, others), (large, large))
    expected = np.asarray([[1.0], [-0.0], [-2.0 ** 126], [-2.0]], np.float32)
    np.testing.assert_array_equal(np.asarray(value).view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(np.asarray(moved), np.asarray(large))
    np.testing.assert_array_equal(np.asarray(guidance.guide(others, ends, 0.0)), np.asarray(ends))
