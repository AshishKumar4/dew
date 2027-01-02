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
from dew.nn.pass_rules import PassReads, ResidualReads, TimeReads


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
