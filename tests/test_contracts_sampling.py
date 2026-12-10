"""Nested-derivative contracts of the samplers' seams: the flow time shift and a guided prediction (ledger
2641; the harness is tests/contract_support.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import EDGES, assert_drawn_contract, contract_draw, normal_draw

from dew.diffusion.schedules.flow import time_shift


@pytest.mark.parametrize("edge", ["normal", "near the least normal"])
def test_a_time_shift_holds_every_order(edge):
    """`schedules.flow.time_shift` (its derivative in the regular form): every order finite wherever float64
    is a normal float32 and the plain shifted time, shift t / (1 + (shift - 1) t), is, over times in (0, 1],
    its domain, and near its least normal; a time past 1 is no time of a schedule's."""
    def plain(t):
        return 3.0 * t / (1 + 2.0 * t)

    def inputs(seed, scale):
        """A seed's times in (0, 1] and their direction at `scale`, and its cotangent."""
        drawn = np.random.default_rng((2644, seed))
        times = jnp.asarray(drawn.uniform(1e-3, 1.0, (9,)) * scale, jnp.float32)
        along = jnp.asarray(drawn.standard_normal(9) * scale, jnp.float32)
        return (times,), (along,), jnp.asarray(drawn.standard_normal(9), jnp.float32)

    assert_drawn_contract(lambda t: time_shift(3.0, t), inputs, EDGES[edge], f"a time shift {edge}",
                          truth_fn=plain, plain_fn=plain)


OPERANDS_BELOW, DIRECTIONS_PAST = 2.0 ** -60, 2.0 ** 120
"""A tabled step's operands' scale and their directions', beside unit weights and directions of them: each
direction 2^180 times its operand, so a derivative in the operands formed under the operands' binade passes
the float's range where its products with the weights' directions, 2^120, do not (row 14281)."""


@pytest.mark.parametrize("edge", [*EDGES, "directions far past their operands"])
def test_a_tabled_steps_linear_form_holds_every_order(edge):
    """`solvers.common._linear` (a tabled step's linear form, a history difference weighed by its own map, its
    weights' derivative the walk's times' through a rule of its own): every order finite wherever float64 is a
    normal float32 and the plain form, w0 x + w1 (a - b), is, its weights moving with the times as its terms
    with the sample, the mixed orders among them (train 1519's P-F3); and so where its weights are of unit
    size and its operands' directions far past them (`OPERANDS_BELOW`, `DIRECTIONS_PAST`), where a derivative
    in the operands of the weights' tangents' sum is the weights' directions times theirs (row 14281)."""
    from jax import lax

    from dew.sampling.solvers.common import _linear

    def linear(timed, x, a, b):
        row = jnp.stack([lax.stop_gradient(timed), jnp.zeros_like(timed), jnp.zeros_like(timed)], axis=-1)
        return _linear(row, timed, [(x,), (a, b)])

    def plain(timed, x, a, b):
        return timed[0] * x + timed[1] * (a - b)

    drawn = contract_draw(1519, ((2,), (9,), (9,), (9,)), (9,))

    def inputs(seed, scale):
        if edge in EDGES:
            return drawn(seed, scale)
        (timed, *operands), (moved, *along), cotangent = drawn(seed, 1.0)
        return ((timed, *(operand * OPERANDS_BELOW for operand in operands)),
                (moved, *(direction * DIRECTIONS_PAST for direction in along)), cotangent)

    assert_drawn_contract(linear, inputs, EDGES.get(edge, DIRECTIONS_PAST),
                          f"a tabled step's linear form {edge}", truth_fn=plain, plain_fn=plain)


TOP, LEAST = 2.0 ** 127, 2.0 ** -126
"""float32's top binade and its least normal."""


@pytest.mark.parametrize("edge", EDGES)
def test_a_guided_prediction_holds_every_order(edge):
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

    assert_drawn_contract(guidance.guide, inputs, EDGES[edge], f"a guided prediction {edge}", truth_fn=affine,
                          plain_fn=affine)
