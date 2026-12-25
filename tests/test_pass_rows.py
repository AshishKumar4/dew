"""The rows of a later pass's tables its weights reach (`dew.nn.pass_rules.active_rows`), which a looped
decoder outside training reads alone."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import as_given, assert_as_exact, dew_path
from test_residual_reads import decoder, moved_draw

from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import (
    ActiveRows,
    PassReads,
    ResidualReads,
    TimeReads,
    active_rows,
    mixed_table,
    weighed_rows,
)


@pytest.mark.parametrize("read_at, step", [(PassReads(5), None), (TimeReads(5), None),
                                           (TimeReads(3, shortcut=True), 0.25),
                                           (TimeReads(3, shortcut=True), 1.0)],
                         ids=["a pass", "a time", "a step", "a full jump"])
def test_a_pass_contracts_the_rows_its_weights_reach_as_it_contracts_every_row(read_at, step):
    """A pass's or a time's weights cut to the run of rows they reach, and its tables' rows read alike, give
    exactly the contraction of every row, at every pass and at times on and between the knots, a pass past the
    rows (which weighs none) among them; the memory's update rows, a shortcut's two rows of a knot one, too:
    one run every token reads, its tables cut to it (`weighed_rows`, a product's), and each token's own (a
    packed document's time, `[B, S, rows]`), every token at its own pass or time, its rows mixed from the
    table at its own run (`mixed_table`)."""
    reads = ResidualReads(1, read_at, memory_lanes=2)
    rng = np.random.default_rng(20021)
    table, lanes = (jnp.asarray(rng.integers(-4, 5, (rows, 3)), jnp.float32)
                    for rows in (read_at.rows, reads.memory_rows))

    def contracted(weights):
        return mixed_table(weights, table), mixed_table(reads.memory_weights(weights), lanes)

    def product(weights):
        (at, held), (update, moved) = weighed_rows(weights, table), weighed_rows(
            reads.memory_weights(weights), lanes)
        return at @ held, update @ moved

    places = jnp.arange(9).reshape(1, 9)
    every = (*(reads.row_weights(index=place, tau=place / 8, step=step) for place in range(9)),
             reads.row_weights(index=places, tau=places / 8, step=step))
    for reader in (contracted, product):
        cut = jax.jit(lambda weights, reader=reader: reader(
            active_rows(weights, read_at.active_rows, read_at.knot_rows)))
        for weights in every:
            for found, whole in zip(cut(weights), contracted(weights), strict=True):
                np.testing.assert_array_equal(found, whole)
    run = min(read_at.rows, read_at.active_rows + read_at.knot_rows)
    weights = reads.row_weights(index=4, tau=0.5, step=step)
    held = weighed_rows(active_rows(weights, read_at.active_rows, read_at.knot_rows), table)[1]
    assert held.shape == (run, 3)
    # Each token's own run of its rows, its tables' rows read at it alone (row 19917), where the run is
    # fewer rows than the reads hold; every row otherwise.
    tokens = active_rows(every[-1], read_at.active_rows, read_at.knot_rows)
    assert isinstance(tokens, ActiveRows) == (run < read_at.rows)
    if isinstance(tokens, ActiveRows):
        assert tokens.weights.shape == (1, 9, run) and tokens.start.shape == (1, 9)


@pytest.mark.parametrize("read_at, step", [(TimeReads(5), None), (TimeReads(5, shortcut=True), 0.25),
                                           (TimeReads(4, shortcut=True), 1.0)],
                         ids=["a knot", "a step at a knot", "a full jump at a knot"])
def test_a_times_derivative_at_a_knot_reaches_both_knots_beside_it(read_at, step):
    """At a knot, where JAX's derivative of the linear weights in the time weighs both knots beside it, a
    time's weights cut to their run (`active_rows`, a knot past the weighted ones) keep the derivative of
    the contraction of every row, the memory's update rows' too (a shortcut's pairs summed into its
    knots); a shortcut's full jump at a knot, its pair's second row its first weighted one, too: one time
    every token reads, and each token's own (a packed document's), a token at every knot, its rows mixed at
    its own run (`mixed_table`). The tables' rows are whole numbers, never zero, so a row a run lost would
    move the derivative, and every product of the derivative's weights is exact, whatever order sums them."""
    reads = ResidualReads(1, read_at, memory_lanes=2)
    rng = np.random.default_rng(20023)
    table, lanes = (jnp.asarray(rng.choice([-3, -2, -1, 1, 2, 3], (rows, 3)), jnp.float32)
                    for rows in (read_at.rows, reads.memory_rows))
    knots = read_at.knots - 1

    def contraction(tau, cut: bool):
        weights = reads.row_weights(tau=tau, step=step)
        run = active_rows(weights, read_at.active_rows, read_at.knot_rows) if cut else weights
        return mixed_table(run, table), mixed_table(reads.memory_weights(run), lanes)

    each = ("each", jnp.arange(knots + 1, dtype=jnp.float32).reshape(1, -1) / knots)
    for knot, tau in (*((knot, jnp.float32(knot / knots)) for knot in range(knots + 1)), each):
        found, whole = (jax.jvp(functools.partial(contraction, cut=cut), (tau,), (jnp.ones_like(tau),))[1]
                        for cut in (True, False))
        for part, (cut, every) in enumerate(zip(found, whole, strict=True)):
            np.testing.assert_array_equal(cut, every, err_msg=f"knot {knot}, part {part}")


def walked(model, variables, tokens, segments):
    """A walk's anchor and the point `refined_point` forms halfway between its ends' offsets (a memory's
    banks' points), as its forward over `tokens`, its documents `segments`, sows them (`REFINEMENT`)."""
    from dew.nn.backbones.looping import refined_point
    from dew.nn.pass_rules import bank_point
    from dew.nn.protocols import REFINEMENT

    walk = model.apply(variables, tokens, segment_ids=segments, mutable=[REFINEMENT])[1][REFINEMENT]
    ends = (bank_point(walk[end][0]) for end in ("first", "last"))
    return walk["anchor"][0], refined_point(*ends, jnp.full(tokens.shape, 0.5))


DOCUMENTS = np.asarray([[1] * 5 + [2] * 7, [1] * 8 + [2] * 4], np.int32)
"""Two packed documents in each row of a draw's twelve tokens (`moved_draw`), numbered from 1."""


@pytest.mark.parametrize("rule, tau, segments", [
    (ResidualReads(1, TimeReads(5), adapter_rank=2), 0.5, None),
    (ResidualReads(1, TimeReads(5, anchor_shift=True), adapter_rank=2, memory_lanes=2, step_gate=True),
     [[0.0, 0.5, 0.75], [0.0, 0.25, 0.6]], DOCUMENTS),
], ids=["a scalar time", "each document's time"])
def test_a_refined_querys_time_derivative_outside_training_is_trainings(rule, tau, segments):
    """The public refined query outside training, its reads cut to their run, has training's derivative in
    its time at a knot (τ = 0.5 of five knots), where JAX's weights' derivative reaches both knots beside
    it: at one time, and at each packed document's own (row 19917), its tokens' weights `[B, S, knots]`
    running from each token's own knot, its anchor shift, step gate and memory mixed at each token's run and
    its reads at every row, documents at knots and between them; the memory update's derivative is the knot
    witness's (`test_a_times_derivative_at_a_knot_...`)."""
    model = decoder(Loop(3, step_norm=False, rule=rule))
    # In float64 as a Python time is, so the float64 truth's weights are its own: float32 elsewhere.
    times = np.asarray(tau, np.float64)

    def tangent(model, *, train: bool):
        def at(variables, tokens):
            anchor, point = walked(model, variables, tokens, segments)

            def field(tau):
                return model.apply(variables, anchor, point, tau, tokens, segment_ids=segments,
                                   train=train, method="refined")

            return jax.jvp(field, (times,), (np.ones_like(times),))[1]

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


@pytest.mark.mesh(devices=2)
def test_each_documents_time_reads_its_own_rows_on_rows_split_over_devices():
    """A refined query outside training at each packed document's own time (row 19917), its rows split over
    two devices of an Explicit mesh, its tokens' runs of knots split as its tokens are and each read from
    the tables whole on every device, computes the query on one device (check 1)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rule = ResidualReads(1, TimeReads(5, anchor_shift=True), adapter_rank=2, memory_lanes=2, step_gate=True)
    model = decoder(Loop(3, step_norm=False, rule=rule))
    # Each row's documents' times, an input of the draw's, so the float64 truth reads them widened.
    times = np.asarray([[0.0, 0.5, 0.75], [0.0, 0.25, 0.6]], np.float32)
    drawn = moved_draw(model)
    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])

    def query(model):
        def at(variables, tokens, times, segments):
            anchor, point = walked(model, variables, tokens, segments)
            return model.apply(variables, anchor, point, times, tokens, segment_ids=segments,
                               method="refined")

        return jax.jit(at)

    @as_given
    def split(variables, tokens, times):
        rows = NamedSharding(mesh, PartitionSpec("data"))
        with jax.set_mesh(mesh):
            held = jax.device_put(variables, NamedSharding(mesh, PartitionSpec()))
            placed = jax.device_put((tokens, times, DOCUMENTS), rows)
            return jax.tree.map(np.asarray, query(model)(held, *placed))

    def alone(model):
        return lambda variables, tokens, times: query(model)(variables, tokens, times, DOCUMENTS)

    assert_as_exact(split, dew_path(alone(model)), lambda seed: (*drawn(seed), times),
                    "a refined query's rows split", seeds=8, truth_fn=alone(model.clone(dtype=jnp.float64)))
