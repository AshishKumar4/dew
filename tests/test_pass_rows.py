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

    cut = jax.jit(lambda weights: contracted(active_rows(weights, read_at.active_rows)))
    for place in range(9):
        weights = reads.row_weights(index=place, tau=place / 8, step=step)
        for found, whole in zip(cut(weights), contracted(weights), strict=True):
            np.testing.assert_array_equal(found, whole)
    assert weighed_rows(active_rows(weights, read_at.active_rows), table)[1].shape == (read_at.active_rows, 3)
    tokens = jnp.broadcast_to(weights, (2, 4, read_at.rows))
    assert active_rows(tokens, read_at.active_rows) is tokens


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
