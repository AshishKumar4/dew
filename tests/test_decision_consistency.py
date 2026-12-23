"""Consistency groups (row 1504): an example's questions that ask the same thing are held to one answer
over a canonical option set, by the generalized Jensen-Shannon divergence of their answers
(`categorical.group_divergence`, checked in test_categorical); the groups ride a row's encoding and a
packed window, a weight of zero reads none of them, and the layouts that would split a group's members
across rows train as one unit."""

import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from decision_support import brief_joint_row, decision_rows, fitted
from model_support import attending
from test_decision_objective import EXAMPLES, SPECIALS, TOKENIZER, tiny_backbone

from dew.data.dataset import DataPartition
from dew.data.pipeline import Rejected
from dew.decision import Choice, DecisionObjective, Example, Group, GroupedExamples, JointSchemaHead, Noul
from dew.decision.layout import SegmentLayout
from dew.decision.rows import Fit, QuestionRows
from dew.decision.task import laid_out, whole_blocks_of
from dew.objectives.base import Step
from dew.training import TrainerAdvanced

NEGATED = Example("the customer was charged twice",
                  {"billing": Noul("Is this about billing?"), "other": Noul("Is this about something else?"),
                   "team": Choice("Which team?", ["billing", "tech", "sales"])},
                  {"billing": "true", "other": "false", "team": "billing"},
                  groups=(Group("billing", {"billing": {"true": "yes", "false": "no"},
                                            "other": {"true": "no", "false": "yes"}}),))
"""Two nouls of one question, one negated, in a group; and a question of no group."""
LAYOUT = fitted(brief_joint_row(), TOKENIZER, SPECIALS, [NEGATED, *EXAMPLES])


@attending("xla")
def test_a_looped_backbones_exit_gate_trains_under_ouros_exit_objective_over_each_passs_answers():
    """A decision over a backbone whose loop has an exit gate trains the gate under Ouro's exit objective
    (`exit_entropy`): each question's label loss at each pass, its answers read off that pass's states by
    the same head, weighted by the chance it exits there at the token its answer is read from, less β times
    that distribution's entropy (`looping.exit_objective`), reported as `exit_ce` and `exit_entropy`; the
    expectation equals the same weighting of the label losses of the backbone stopped at each pass
    (`with_passes`), each of which holds that pass's states. The gate takes a gradient from the term, and
    none without it, where it stays at its draw (the train review of trains 734-740: a decision run's gate
    trained under no objective)."""
    from dew.nn.backbones.decoder_stack import Loop

    backbone = tiny_backbone().clone(max_seq_len=LAYOUT.max_len, loop=Loop(steps=3, exit_gate=True))
    head = JointSchemaHead(32, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)
    gated = DecisionObjective(backbone, tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT, head=head,
                              exit_entropy=0.1)
    plain = DecisionObjective(backbone, tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT, head=head)
    reader = decision_rows([NEGATED, NEGATED], None, objective=gated.data(), tokens=LAYOUT.max_len)
    [batch] = list(itertools.islice(reader.train(DataPartition()), 1))
    variables = gated.init(jax.random.key(0))
    # A gate drawn off its zeros, so the passes' exit chances differ.
    def drawn(path, leaf):
        moved = 0.3 * jax.random.normal(jax.random.key(len(str(path))), leaf.shape, leaf.dtype)
        return leaf + moved if "early_exit_gate" in jax.tree_util.keystr(path) else leaf

    params = jax.tree_util.tree_map_with_path(drawn, variables["params"])
    variables = {**variables, "params": params}
    step = Step(jnp.asarray(0), jax.random.key(1), None)
    _, aux = gated.loss(variables, batch, step)
    assert {"exit_ce", "exit_entropy"} <= set(aux.metrics)

    inputs = laid_out(batch, gated.bounds.segments, spans_in_context=gated.spans_in_context,
                      whole_blocks=whole_blocks_of(gated.layout), attention=gated.layout.attention)
    scored = np.asarray(batch["scored"], np.float64)
    charges = []
    for steps in (1, 2, 3):
        stopped = dataclasses.replace(backbone, loop=Loop(steps=steps, exit_gate=True))
        model = dataclasses.replace(gated.model, backbone=stopped)
        charge, _ = gated._charge(model.logits(variables, inputs), inputs, batch)
        charges.append(np.asarray(charge, np.float64))

    def scored_mean(values) -> float:
        return float(np.sum(values * scored) / np.sum(scored))

    # The expectation under each question's exit distribution lies between its passes' least and most
    # losses, and is no one pass's: the gate drawn off its zeros weighs them apart.
    stacked = np.stack(charges)
    expected = float(aux.metrics["exit_ce"])
    assert scored_mean(stacked.min(axis=0)) <= expected <= scored_mean(stacked.max(axis=0))
    assert all(expected != scored_mean(charge) for charge in charges)
    assert float(aux.metrics["exit_entropy"]) > 0

    def gate_gradient(objective):
        gradient = jax.grad(lambda params: objective.reduce_loss(objective.loss(
            {**variables, "params": params}, batch, step)[0])[0])(variables["params"])
        return [leaf for path, leaf in jax.tree_util.tree_leaves_with_path(gradient)
                if "early_exit_gate" in jax.tree_util.keystr(path)]

    assert all(np.any(np.asarray(leaf) != 0) for leaf in gate_gradient(gated))
    assert all(not np.any(np.asarray(leaf)) for leaf in gate_gradient(plain))


PARAPHRASED = GroupedExamples(
    (Example("the customer was charged twice", {"billing": Noul("Is this about billing?")},
             {"billing": "true"}),
     Example("the client paid two times", {"charge": Noul("Is this a charging problem?"),
                                           "team": Choice("Which team?", ["billing", "tech", "sales"])},
             {"team": "billing"}),
     Example("charged twice, the customer was", {"other": Noul("Is this about something else?")}, {})),
    groups=(Group("billing", {"0.billing": {"true": "yes", "false": "no"},
                              "1.charge": {"true": "yes", "false": "no"},
                              "2.other": {"true": "no", "false": "yes"}}),))
"""One question asked in three rows of their own: paraphrased, its state reworded, and negated, one
member unlabelled; and an ungrouped question beside one of them."""


@attending("xla")
def test_a_unit_no_window_holds_trains_its_examples_apart_and_one_without_a_label_is_rejected():
    """A unit of rows the packer places whole: past a window's tokens its examples train apart, each a
    row of its own that fits alone, none dropped for its group, and with no labelled question it is
    rejected as unlabelled; an example's own groups under a layout of a question a row are such a unit,
    where the run once refused them."""
    layout = SegmentLayout.state_first_row(max_len=512)
    objective = DecisionObjective(tiny_backbone().clone(max_seq_len=512), tokenizer=TOKENIZER,
                                  specials=SPECIALS, layout=layout, consistency=0.5)
    fit = Fit(layout, TOKENIZER, SPECIALS, objective.model.head, context_length=None, grouped=True,
              bounds=objective.bounds)
    unit = fit.map({"example": NEGATED})
    assert not isinstance(unit, Rejected) and "decision_unit" in unit
    long = GroupedExamples(tuple(Example("charged " * 200, {"billing": Noul("Is this about billing?")},
                                         {"billing": "true"}) for _ in range(3)),
                           groups=(Group("billing", {f"{index}.billing": {"true": "yes", "false": "no"}
                                                     for index in range(3)}),))
    apart = fit.map({"example": long})
    assert not isinstance(apart, Rejected) and "decision_unit" not in apart
    assert [row["decision"].example for row in QuestionRows().flat_map(apart)] == list(long.examples)
    unlabelled = dataclasses.replace(PARAPHRASED, examples=tuple(
        dataclasses.replace(example, answers={}) for example in PARAPHRASED.examples))
    assert fit.map({"example": unlabelled}) == Rejected("unlabelled")


@attending("xla")
def test_a_decision_run_training_an_exit_gate_steps_at_one_pass_of_a_sampled_count():
    """A decision run training a looped backbone's exit gate (`exit_entropy`) under a sampled pass count
    (`SampledPasses`) whose law draws one pass plans and steps (row 9691: the step of one pass held no
    `exit_ce` or `exit_entropy`, other than its cap's, and planning refused it): at one pass the loss's
    metrics are its cap's tree, `exit_ce` the one pass's label loss and `exit_entropy` none, one pass
    exiting surely."""
    import optax

    from dew.nn.backbones.decoder_stack import Loop
    from dew.training import Trainer
    from dew.training.phase_passes import SampledPasses

    backbone = tiny_backbone().clone(max_seq_len=LAYOUT.max_len, loop=Loop(steps=3, exit_gate=True))
    head = JointSchemaHead(32, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)

    def gated(model):
        return DecisionObjective(model, tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT, head=head,
                                 exit_entropy=0.1)

    capped, once = gated(backbone), gated(backbone.with_passes(1))
    reader = decision_rows([NEGATED, NEGATED], None, objective=capped.data(), tokens=LAYOUT.max_len)
    [batch] = list(itertools.islice(reader.train(DataPartition()), 1))
    variables = capped.init(jax.random.key(0))
    step = Step(jnp.asarray(0), jax.random.key(1), None)
    # Each loss one compiled program: applied op by op, each of a looped loss's operations compiles on its
    # own (row 12804).
    loss, aux = jax.jit(once.loss)(variables, batch, step)
    _, capped_aux = jax.jit(capped.loss)(variables, batch, step)
    assert jax.tree.structure(aux.metrics) == jax.tree.structure(capped_aux.metrics)
    assert [(leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(aux.metrics)] == [
        (leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(capped_aux.metrics)]
    assert float(aux.metrics["exit_ce"]) == float(loss.mean()[0])
    assert float(aux.metrics["exit_entropy"]) == 0.0
    data = decision_rows(EXAMPLES, 8, objective=capped.data())
    # A law of mean 1.2 over at most three passes draws one pass at most of its steps.
    law = SampledPasses(mean=1.2, dispersion=0.5, cap=3)
    trainer = Trainer(capped, optax.adam(1e-3), key=0, advanced=TrainerAdvanced(sampled_passes=law))
    assert int(trainer.fit(data, steps=3, log_every=100).step) == 3
