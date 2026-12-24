"""The rows of a later pass's tables its weights reach (`dew.nn.pass_rules.active_rows`), which a looped
decoder outside training reads alone."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact, dew_path
from test_residual_reads import decoder, moved_draw

from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import PassReads, ResidualReads, TimeReads, active_rows, weighed_rows


@pytest.mark.parametrize("read_at, step", [(PassReads(5), None), (TimeReads(5), None),
                                           (TimeReads(3, shortcut=True), 0.25),
                                           (TimeReads(3, shortcut=True), 1.0)],
                         ids=["a pass", "a time", "a step", "a full jump"])
def test_a_pass_contracts_the_rows_its_weights_reach_as_it_contracts_every_row(read_at, step):
    """A pass's or a time's weights cut to the run of rows they reach, and its tables' rows cut alike, give
    exactly the contraction of every row, at every pass and at times on and between the knots, a pass past the
    rows (which weighs none) among them; the memory's update rows, a shortcut's two rows of a knot one, too. A
    token's own weights, whose rows differ by token, stay whole."""
    reads = ResidualReads(1, read_at, memory_lanes=2)
    rng = np.random.default_rng(20021)
    table, lanes = (jnp.asarray(rng.integers(-4, 5, (rows, 3)), jnp.float32)
                    for rows in (read_at.rows, reads.memory_rows))

    def contracted(weights):
        (at, held), (update, moved) = weighed_rows(weights, table), weighed_rows(
            reads.memory_weights(weights), lanes)
        return at @ held, update @ moved

    cut = jax.jit(lambda weights: contracted(active_rows(weights, read_at.active_rows, read_at.knot_rows)))
    for place in range(9):
        weights = reads.row_weights(index=place, tau=place / 8, step=step)
        for found, whole in zip(cut(weights), contracted(weights), strict=True):
            np.testing.assert_array_equal(found, whole)
    run = min(read_at.rows, read_at.active_rows + read_at.knot_rows)
    held = weighed_rows(active_rows(weights, read_at.active_rows, read_at.knot_rows), table)[1]
    assert held.shape == (run, 3)
    tokens = jnp.broadcast_to(weights, (2, 4, read_at.rows))
    assert active_rows(tokens, read_at.active_rows, read_at.knot_rows) is tokens


@pytest.mark.parametrize("read_at, step", [(TimeReads(5), None), (TimeReads(5, shortcut=True), 0.25),
                                           (TimeReads(4, shortcut=True), 1.0)],
                         ids=["a knot", "a step at a knot", "a full jump at a knot"])
def test_a_times_derivative_at_a_knot_reaches_both_knots_beside_it(read_at, step):
    """At a knot, where JAX's derivative of the linear weights in the time weighs both knots beside it, a
    time's weights cut to their run (`active_rows`, a knot past the weighted ones) keep the derivative of
    the contraction of every row, the memory's update rows' too (a shortcut's pairs summed into its
    knots); a shortcut's full jump at a knot, its pair's second row its first weighted one, too."""
    reads = ResidualReads(1, read_at, memory_lanes=2)
    rng = np.random.default_rng(20023)
    table, lanes = (jnp.asarray(rng.normal(size=(rows, 3)), jnp.float32)
                    for rows in (read_at.rows, reads.memory_rows))
    knots = read_at.knots - 1

    def contraction(tau, cut: bool):
        weights = reads.row_weights(tau=tau, step=step)
        run = active_rows(weights, read_at.active_rows, read_at.knot_rows) if cut else weights
        (at, held), (update, moved) = weighed_rows(run, table), weighed_rows(reads.memory_weights(run), lanes)
        return at @ held, update @ moved

    for knot in range(knots + 1):
        tau = jnp.float32(knot / knots)
        found, whole = (jax.jvp(functools.partial(contraction, cut=cut), (tau,), (jnp.float32(1.0),))[1]
                        for cut in (True, False))
        for part, (cut, every) in enumerate(zip(found, whole, strict=True)):
            np.testing.assert_array_equal(cut, every, err_msg=f"knot {knot}, part {part}")


@pytest.mark.parametrize("rule", [
    ResidualReads(1, TimeReads(5), adapter_rank=2),
    ResidualReads(1, TimeReads(5, shortcut=True), memory_lanes=2),
], ids=["adapted reads", "a shortcut's memory"])
def test_a_refined_querys_time_derivative_outside_training_is_trainings(rule):
    """The public refined query outside training, its reads and memory update cut to their run, has
    training's derivative in its time at a knot (τ = 0.5 of five knots), where JAX's weights' derivative
    reaches both knots beside it."""
    from dew.nn.backbones.looping import refined_point
    from dew.nn.protocols import REFINEMENT

    model = decoder(Loop(3, step_norm=False, rule=rule))

    def tangent(model, *, train: bool):
        def at(variables, tokens):
            walk = model.apply(variables, tokens, mutable=[REFINEMENT])[1][REFINEMENT]
            point = refined_point(walk["first"][0], walk["last"][0], jnp.full(tokens.shape, 0.5))

            def field(tau):
                return model.apply(variables, walk["anchor"][0], point, tau, tokens, train=train,
                                   method="refined")

            return jax.jvp(field, (0.5,), (1.0,))[1]

        return jax.jit(at)

    assert_as_exact(tangent(model, train=False), dew_path(tangent(model, train=True)), moved_draw(model),
                    "a refined query's time derivative", seeds=8,
                    truth_fn=tangent(model.clone(dtype=jnp.float64), train=True))


@pytest.mark.parametrize("rule", [
    ResidualReads(1, PassReads(4), previous_weight=0.5, adapter_rank=2, memory_lanes=2, step_gate=True,
                  bridge_init=0.08, bridge_rank=4),
    ResidualReads.loop_res(1, PassReads(4), previous_weight=0.5),
    ResidualReads(1, TimeReads(3, anchor_shift=True, shortcut=True), adapter_rank=2, memory_lanes=2,
                  step_gate=True, identity_keys=True),
], ids=["departures by pass", "mixtures by pass", "departures by time"])
def test_a_looped_decoder_outside_training_reads_its_active_rows_as_training_reads_every_row(rule):
    """Inference's later passes, their reads, adapters, identity queries, anchor shift, gates and memory each
    at the rows the pass weighs, compute the logits training's passes compute over every row (check 1)."""
    model = decoder(Loop(3, step_norm=False, rule=rule))

    def passes(model, *, train: bool):
        return jax.jit(functools.partial(model.apply, train=train))

    assert_as_exact(passes(model, train=False), dew_path(passes(model, train=True)), moved_draw(model),
                    "a looped decoder's active rows", seeds=8,
                    truth_fn=passes(model.clone(dtype=jnp.float64), train=True))
